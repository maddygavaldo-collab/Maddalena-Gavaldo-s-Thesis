from __future__ import annotations

import math
import random
import time
from collections import OrderedDict
from statistics import mean, pstdev
from typing import Any, Callable, Dict, List, Optional, Tuple

from cost_models import HARD_INFEASIBLE_COST, WARMUP_GRADES, WARMUP_LENGTH, evaluate_sequence
from data_models import ProcessParams, Scenario, Slab
from genai_layer import generate_candidate_moves as genai_generate_candidate_moves

Schedule = List[int]
Population = List[Schedule]
KpiDict = Dict[str, Any]
HistoryRow = Dict[str, Any]

InitWithLLMFn = Callable[[List[Slab], int, Scenario], Population]
RepairWithLLMFn = Callable[[Schedule, List[Slab], Scenario, int, KpiDict], Optional[Schedule]]

# NB: diversification può accettare kwargs (base_perm/best_kpis/log_fn) -> tipiamo largo
DiversifyWithLLMFn = Callable[..., Population]

LogFn = Callable[[str, Dict[str, Any]], None]


def evaluate_permutation(
    perm: Schedule,
    slabs: List[Slab],
    params: ProcessParams,
    scenario: Scenario,
) -> Tuple[float, KpiDict]:
    sequence = [slabs[i] for i in perm]
    return evaluate_sequence(sequence, params, scenario)


def evaluate_permutation_cost(
    perm: Schedule,
    slabs: List[Slab],
    params: ProcessParams,
    scenario: Scenario,
) -> float:
    cost, _ = evaluate_permutation(perm, slabs, params, scenario)
    return cost


def random_permutation(n: int) -> Schedule:
    perm = list(range(n))
    random.shuffle(perm)
    return perm


def _sanitize_perm(perm: Schedule, n: int) -> Schedule:
    seen = set()
    cleaned: List[int] = []
    for x in perm:
        try:
            i = int(x)
        except Exception:
            continue
        if 0 <= i < n and i not in seen:
            seen.add(i)
            cleaned.append(i)

    missing = [i for i in range(n) if i not in seen]
    random.shuffle(missing)
    cleaned.extend(missing)
    return cleaned[:n]


def repair_hard_constraints(perm: Schedule, slabs: List[Slab]) -> Schedule:
    n = len(slabs)
    if n <= 1:
        return perm

    perm = _sanitize_perm(perm, n)

    warmup = [idx for idx in perm if slabs[idx].grade in WARMUP_GRADES]
    nonwarm = [idx for idx in perm if slabs[idx].grade not in WARMUP_GRADES]

    warmup_sorted = sorted(warmup, key=lambda i: float(slabs[i].width))
    warmup_zone: List[int] = list(warmup_sorted)

    if len(warmup_zone) < WARMUP_LENGTH:
        needed = WARMUP_LENGTH - len(warmup_zone)
        warmup_zone.extend(nonwarm[:needed])
        nonwarm = nonwarm[needed:]

    first_block = warmup_zone[:WARMUP_LENGTH]
    rest = warmup_zone[WARMUP_LENGTH:] + nonwarm

    first_block = sorted(first_block, key=lambda i: float(slabs[i].width))
    return first_block + rest


def repair_ga_child(perm: Schedule, slabs: List[Slab]) -> Schedule:
    perm = repair_hard_constraints(perm, slabs)

    if len(perm) <= WARMUP_LENGTH + 1:
        return perm

    post = perm[WARMUP_LENGTH:]
    for _ in range(2):
        changed = False
        for i in range(len(post) - 1):
            w1 = float(slabs[post[i]].width)
            w2 = float(slabs[post[i + 1]].width)
            if w2 > w1:
                post[i], post[i + 1] = post[i + 1], post[i]
                changed = True
        if not changed:
            break

    return perm[:WARMUP_LENGTH] + post


def order_crossover(parent1: Schedule, parent2: Schedule) -> Schedule:
    n = len(parent1)
    a, b = sorted(random.sample(range(n), 2))
    child: List[Optional[int]] = [None] * n  # type: ignore
    child[a : b + 1] = parent1[a : b + 1]

    p2_idx = 0
    for i in range(n):
        if child[i] is None:
            while parent2[p2_idx] in child:
                p2_idx += 1
            child[i] = parent2[p2_idx]
    return child  # type: ignore


def mutate_swap(perm: Schedule, p_mut: float) -> None:
    if random.random() >= p_mut:
        return
    i, j = random.sample(range(len(perm)), 2)
    perm[i], perm[j] = perm[j], perm[i]


def tournament_selection(population: Population, fitnesses: List[float], k: int = 3) -> Schedule:
    best_idx: Optional[int] = None
    for _ in range(k):
        i = random.randrange(len(population))
        if best_idx is None or fitnesses[i] < fitnesses[best_idx]:
            best_idx = i
    return population[best_idx].copy()  # type: ignore


def create_initial_population(
    slabs: List[Slab],
    pop_size: int,
    scenario: Scenario,
    use_llm_init: bool = False,
    llm_init_fn: Optional[InitWithLLMFn] = None,
) -> Population:
    n = len(slabs)
    population: Population = []

    if use_llm_init and llm_init_fn is not None:
        init_n = int(getattr(scenario.llm, "init_n", 0)) or pop_size
        guided = llm_init_fn(slabs, init_n, scenario)
        for perm in guided:
            if len(perm) == n:
                population.append(repair_ga_child(perm, slabs))

    while len(population) < pop_size:
        perm = repair_ga_child(random_permutation(n), slabs)
        population.append(perm)

    return population


def _trigger_exceeded(kpis: KpiDict, scenario: Scenario) -> bool:
    llm = scenario.llm

    wt = float(kpis.get("weighted_tardiness", 0.0))
    dv = float(kpis.get("deadline_violations", 0.0))
    mono = float(kpis.get("warmup_width_mono_violations", 0.0))
    post_mono = float(kpis.get("post_warmup_width_mono_violations", 0.0))

    if llm.repair_trigger_weighted_tardiness > 0 and wt > llm.repair_trigger_weighted_tardiness:
        return True
    if llm.repair_trigger_deadline_violations > 0 and dv > llm.repair_trigger_deadline_violations:
        return True
    if llm.repair_trigger_width_mono_violations > 0 and mono > llm.repair_trigger_width_mono_violations:
        return True
    if llm.repair_trigger_post_width_mono_violations > 0 and post_mono > llm.repair_trigger_post_width_mono_violations:
        return True

    return False


def compute_post_warmup_increases(
    perm: Schedule,
    slabs: List[Slab],
    warmup_len: int = WARMUP_LENGTH,
) -> Tuple[List[int], List[Dict[str, Any]]]:
    increase_positions: List[int] = []
    pairs: List[Dict[str, Any]] = []

    if len(perm) < 2:
        return increase_positions, pairs

    for pos in range(max(warmup_len, 1), len(perm)):
        prev_idx = perm[pos - 1]
        cur_idx = perm[pos]
        w_prev = float(slabs[prev_idx].width)
        w_cur = float(slabs[cur_idx].width)

        if w_cur > w_prev:
            increase_positions.append(pos + 1)  # 1-based
            pairs.append(
                {
                    "pos": pos + 1,
                    "prev": {"index": int(prev_idx), "width": w_prev},
                    "curr": {"index": int(cur_idx), "width": w_cur},
                    "delta_width": float(w_cur - w_prev),
                }
            )

    pairs.sort(key=lambda d: float(d.get("delta_width", 0.0)), reverse=True)
    return increase_positions, pairs


def compute_top_tardy_slabs_estimate(
    perm: Schedule,
    slabs: List[Slab],
    process_params: ProcessParams,
    top_k: int = 5,
) -> List[Dict[str, Any]]:
    hsm = process_params.hsm

    def rolling_time(s: Slab) -> float:
        base = float(getattr(hsm, "base_rolling_time", 1.0) or 1.0)
        cL = float(getattr(hsm, "time_coeff_length", 0.0) or 0.0)
        cT = float(getattr(hsm, "time_coeff_thickness", 0.0) or 0.0)

        # Allineamento con cost_models:
        # length in mm -> meters, thickness in mm -> cm
        length_m = float(s.length) / 1000.0
        thick_cm = float(s.thickness) / 10.0

        return base + cL * length_m + cT * thick_cm

    t = 0.0
    rows: List[Dict[str, Any]] = []
    for pos, idx in enumerate(perm, start=1):
        s = slabs[idx]
        t += rolling_time(s)
        if s.deadline is None:
            continue
        dl = float(s.deadline)
        tard = max(0.0, t - dl)
        pr = int(s.priority_level) if getattr(s, "priority_level", None) is not None else 1
        wt = tard * max(1, pr)

        if tard > 0:
            rows.append(
                {
                    "index": int(idx),
                    "pos": int(pos),
                    "deadline_min": float(dl),
                    "completion_est_min": float(t),
                    "tardiness_est_min": float(tard),
                    "priority_level": int(pr),
                    "weighted_tardiness_est": float(wt),
                }
            )

    rows.sort(key=lambda r: r["weighted_tardiness_est"], reverse=True)
    return rows[: max(1, int(top_k))]


def _numeric_badness_metrics(kpis: KpiDict) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for k, v in (kpis or {}).items():
        if k in (
            "post_warmup_increase_positions",
            "post_warmup_increase_pairs",
            "top_tardy_slabs_est",
            "candidate_moves",
            "candidate_id",
        ):
            continue
        if isinstance(v, (int, float)):
            fv = float(v)
            if not (isinstance(v, float) and math.isnan(v)):
                out[k] = fv
    return out


def _accept_any_improvement_when_cost_close(
    old_cost: float,
    old_kpis: KpiDict,
    new_cost: float,
    new_kpis: KpiDict,
    *,
    cost_tol_abs: float,
    cost_tol_rel: float,
    metric_tol_abs: float,
) -> Tuple[bool, str]:
    # Se siamo in regime hard-infeasible, il costo è "clippato" a 1e12 e la tolleranza relativa esplode.
    # In quel caso ha senso usare solo la tolleranza assoluta.
    if old_cost >= 0.9 * HARD_INFEASIBLE_COST:
        cost_tol = float(cost_tol_abs)
    else:
        cost_tol = max(float(cost_tol_abs), float(cost_tol_rel) * abs(float(old_cost)))

    if new_cost > old_cost + cost_tol:
        return False, f"cost_worse(new={new_cost:.3f} old={old_cost:.3f} tol={cost_tol:.3f})"

    oldm = _numeric_badness_metrics(old_kpis)
    newm = _numeric_badness_metrics(new_kpis)
    keys = set(oldm.keys()) | set(newm.keys())

    best_down: Tuple[str, float] | None = None
    for k in keys:
        o = float(oldm.get(k, 0.0))
        n = float(newm.get(k, 0.0))
        d = n - o
        if d < -metric_tol_abs:
            if best_down is None or d < best_down[1]:
                best_down = (k, d)

    if best_down is not None:
        return True, f"kpi_improve({best_down[0]} Δ={best_down[1]:+.3f}, cost_tol={cost_tol:.3f})"

    return False, "no_improvement(cost≈same, kpis≈same)"


def _pool_add_or_update(pool: List[Tuple[Schedule, int]], sched: Schedule, protect_gens: int) -> None:
    """
    Pool di schedule protette.

    Dedup su tuple(schedule).
    IMPORTANTE: se già presente, aggiorna remaining e la sposta IN CODA
    (così la pool ha un ordine "recency-aware").
    """
    if protect_gens <= 0:
        return

    key = tuple(sched)
    for i, (s, rem) in enumerate(pool):
        if tuple(s) == key:
            new_rem = max(int(rem), int(protect_gens))
            # sposta in coda (più recente)
            pool.pop(i)
            pool.append((s, new_rem))
            return

    pool.append((sched.copy(), int(protect_gens)))


def _cap_pool_keep_last_unique(
    pool: List[Tuple[Schedule, int]],
    cap: int,
) -> List[Tuple[Schedule, int]]:
    """
    Cappa in modo robusto:
    - dedup per schedule
    - se la stessa schedule appare più volte, vince l'ULTIMA (più recente)
    - tiene solo gli ultimi 'cap' unici
    """
    if cap <= 0:
        return pool

    od: "OrderedDict[Tuple[int, ...], int]" = OrderedDict()
    for sched, rem in pool:
        od[tuple(sched)] = int(rem)

    items = list(od.items())[-cap:]
    return [(list(key), rem) for key, rem in items]


def _pop_from_protected_pool(
    pool: List[Tuple[Schedule, int]],
    *,
    max_keep: int,
) -> Tuple[List[Schedule], List[Tuple[Schedule, int]]]:
    """
    Estrae gli “elites protetti” da inserire nella prossima popolazione e decrementa i contatori.
    Ritorna: (elites, new_pool_decremented)
    """
    elites: List[Schedule] = []
    new_pool: List[Tuple[Schedule, int]] = []

    # Ordina per remaining decrescente: prima quelli “più urgenti”
    pool_sorted = sorted(pool, key=lambda x: int(x[1]), reverse=True)

    for sched, rem in pool_sorted:
        rem_i = int(rem)
        if rem_i <= 0:
            continue
        if len(elites) < max_keep:
            elites.append(sched.copy())
        rem_i2 = rem_i - 1
        if rem_i2 > 0:
            new_pool.append((sched.copy(), rem_i2))

    return elites, new_pool


def run_ga(
    slabs: List[Slab],
    process_params: ProcessParams,
    scenario: Scenario,
    pop_size: int = 50,
    max_generations: int = 5000,
    p_crossover: float = 0.95,
    p_mutation: float = 0.35,
    tournament_k: int = 3,
    patience: int = 200,
    min_delta: float = 5.0,
    time_budget_seconds: float = 0.0,
    rel_patience: int = 0,
    min_rel_improvement: float = 0.0,
    verbose: bool = True,
    use_llm_init: bool = False,
    use_llm_repair: bool = False,
    llm_init_fn: Optional[InitWithLLMFn] = None,
    llm_repair_fn: Optional[RepairWithLLMFn] = None,
    repair_every: int = 20,
    repair_rate: float = 0.0,
    repair_random_frac: float = 0.2,
    use_llm_diversification: bool = False,
    llm_diversify_fn: Optional[DiversifyWithLLMFn] = None,
    diversify_every: int = 50,
    n_diversity: int = 2,
    elitism_k: int = 2,
    log_llm_fn: Optional[LogFn] = None,
) -> Tuple[Schedule, float, KpiDict, List[float], List[HistoryRow]]:
    n = len(slabs)
    t0 = time.perf_counter()

    max_repairs_per_gen = int(getattr(scenario.llm, "max_repairs_per_gen", 0))
    max_repairs_total = int(getattr(scenario.llm, "max_repairs_total", 0))
    repair_only_if_infeasible = bool(getattr(scenario.llm, "repair_only_if_infeasible", False))
    remaining_budget = max_repairs_total  # 0 => unlimited

    # ---- ELITISM (keep best solutions in population)
    elitism_k_cfg = int(getattr(scenario.llm, "elitism_k", elitism_k) or 0)
    elitism_k_cfg = max(0, min(pop_size, elitism_k_cfg))


    # ---- Protection settings for immigrants (diversification)
    protect_gens = int(getattr(scenario.llm, "diversify_protect_gens", 0) or 0)
    protect_gens = max(0, min(500, protect_gens))
    protect_max = int(getattr(scenario.llm, "diversify_protect_max", 6) or 6)
    protect_max = max(0, min(pop_size, protect_max))
    protected_pool: List[Tuple[Schedule, int]] = []

    protect_pool_cap = int(getattr(scenario.llm, "diversify_protect_pool_cap", 200) or 200)
    protect_pool_cap = max(0, min(5000, protect_pool_cap))

    population = create_initial_population(
        slabs=slabs,
        pop_size=pop_size,
        scenario=scenario,
        use_llm_init=use_llm_init,
        llm_init_fn=llm_init_fn,
    )

    fitnesses = [evaluate_permutation_cost(p, slabs, process_params, scenario) for p in population]

    best_cost_history: List[float] = []
    history_rows: List[HistoryRow] = []

    best_idx = min(range(pop_size), key=lambda i: fitnesses[i])
    best_perm = population[best_idx].copy()
    best_cost, best_kpis = evaluate_permutation(best_perm, slabs, process_params, scenario)

    for gen in range(max_generations):
        if time_budget_seconds and time_budget_seconds > 0:
            elapsed = time.perf_counter() - t0
            if elapsed >= time_budget_seconds:
                if verbose:
                    print(f"[TIME BUDGET] Gen {gen}: elapsed={elapsed:.1f}s >= budget={time_budget_seconds:.1f}s. Stopping.")
                break

        repair_attempted = 0
        repair_accepted = 0
        repair_skipped = 0

        div_attempted = 0
        div_injected = 0

        # ---- PROTECTION: porta avanti alcuni “immigrati” per N generazioni
        protected_elites: List[Schedule] = []
        if protect_max > 0 and protected_pool:
            protected_elites, protected_pool = _pop_from_protected_pool(protected_pool, max_keep=protect_max)

        # ---- generational replacement
        new_population: Population = []
        seen_keys: set[tuple[int, ...]] = set()

        def _push_unique(p: Schedule) -> None:
            if len(new_population) >= pop_size:
                return
            key = tuple(p)
            if key in seen_keys:
                return
            seen_keys.add(key)
            new_population.append(repair_ga_child(p, slabs))

        # 1) PROTECTION: porta avanti alcuni “immigrati” per N generazioni
        for e in protected_elites:
            _push_unique(e)

        # 2) ELITISM: garantisce che il best non venga mai perso
        if elitism_k_cfg > 0:
            # prima il global best (quello “migliore di sempre”)
            _push_unique(best_perm)

            # poi i migliori della popolazione corrente (per completare elitism_k_cfg)
            if elitism_k_cfg > 1:
                best_idx_sorted = sorted(range(pop_size), key=lambda i: fitnesses[i])
                for i in best_idx_sorted:
                    if len(new_population) >= pop_size:
                        break
                    if len(seen_keys) >= elitism_k_cfg + len(protected_elites):
                        # non rigidissimo, ma evita che elitism diventi metà popolazione
                        break
                    _push_unique(population[i])

        # 3) fill con offspring finché raggiungi pop_size
        while len(new_population) < pop_size:
            parent1 = tournament_selection(population, fitnesses, k=tournament_k)
            parent2 = tournament_selection(population, fitnesses, k=tournament_k)

            if random.random() < p_crossover:
                child1 = order_crossover(parent1, parent2)
                child2 = order_crossover(parent2, parent1)
            else:
                child1 = parent1.copy()
                child2 = parent2.copy()

            mutate_swap(child1, p_mutation)
            mutate_swap(child2, p_mutation)

            child1 = repair_ga_child(child1, slabs)
            child2 = repair_ga_child(child2, slabs)

            _push_unique(child1)
            _push_unique(child2)

        population = new_population
        fitnesses = [evaluate_permutation_cost(p, slabs, process_params, scenario) for p in population]

        gen_best_idx = min(range(pop_size), key=lambda i: fitnesses[i])
        gen_best_cost = fitnesses[gen_best_idx]
        if gen_best_cost < best_cost:
            best_perm = population[gen_best_idx].copy()
            best_cost, best_kpis = evaluate_permutation(best_perm, slabs, process_params, scenario)

        do_repair = (
            use_llm_repair
            and llm_repair_fn is not None
            and repair_every > 0
            and gen > 0
            and (gen % repair_every == 0)
        )

        if do_repair:
            if max_repairs_per_gen > 0:
                n_to_try = max_repairs_per_gen
            else:
                n_to_try = max(1, int(pop_size * max(0.0, repair_rate)))

            n_to_try = min(n_to_try, pop_size)

            if max_repairs_total > 0:
                if remaining_budget <= 0:
                    n_to_try = 0
                else:
                    n_to_try = min(n_to_try, remaining_budget)

            candidates_idx: List[int] = []
            if n_to_try > 0:
                flagged: List[Tuple[float, int]] = []
                unflagged: List[Tuple[float, int]] = []

                for i in range(pop_size):
                    perm_i = population[i]
                    cost_i, kpis_i = evaluate_permutation(perm_i, slabs, process_params, scenario)
                    hard_inf = float(kpis_i.get("hard_infeasible", 0.0)) > 0.0
                    trig_bad = _trigger_exceeded(kpis_i, scenario)
                    is_flagged = hard_inf or trig_bad

                    if is_flagged:
                        flagged.append((cost_i, i))
                    else:
                        unflagged.append((cost_i, i))

                # peggiori prima (reverse=True) così ripariamo quelli più brutti
                flagged_sorted = [i for _, i in sorted(flagged, key=lambda x: x[0], reverse=True)]
                candidates_idx.extend(flagged_sorted[:n_to_try])

                if not repair_only_if_infeasible and len(candidates_idx) < n_to_try:
                    need = n_to_try - len(candidates_idx)
                    unflagged_sorted = [i for _, i in sorted(unflagged, key=lambda x: x[0], reverse=True)]
                    candidates_idx.extend(unflagged_sorted[:need])

                rr = float(repair_random_frac or 0.0)
                rr = max(0.0, min(1.0, rr))
                if rr > 0 and len(candidates_idx) > 2:
                    tail = candidates_idx[1:]
                    n_shuffle = int(round(len(tail) * rr))
                    n_shuffle = max(0, min(n_shuffle, len(tail)))
                    if n_shuffle > 1:
                        sub = tail[:n_shuffle]
                        random.shuffle(sub)
                        tail[:n_shuffle] = sub
                        candidates_idx = [candidates_idx[0]] + tail

                seen: set[int] = set()
                uniq: List[int] = []
                for i in candidates_idx:
                    if i not in seen:
                        seen.add(i)
                        uniq.append(i)
                candidates_idx = uniq[:n_to_try]

            for idx in candidates_idx:
                if max_repairs_total > 0 and remaining_budget <= 0:
                    break

                perm = population[idx]
                cost, kpis = evaluate_permutation(perm, slabs, process_params, scenario)

                inc_pos, inc_pairs = compute_post_warmup_increases(perm, slabs, warmup_len=WARMUP_LENGTH)
                top_tardy = compute_top_tardy_slabs_estimate(perm, slabs, process_params, top_k=5)

                kpis_for_llm = dict(kpis)
                kpis_for_llm["candidate_id"] = int(idx)
                kpis_for_llm["post_warmup_increase_positions"] = inc_pos
                kpis_for_llm["post_warmup_increase_pairs"] = inc_pairs
                kpis_for_llm["top_tardy_slabs_est"] = top_tardy

                # Candidate moves nel formato genai_layer (1-based, "op")
                candidate_moves = genai_generate_candidate_moves(
                    perm=perm,
                    slabs=slabs,
                    scenario=scenario,
                    kpis_for_llm=kpis_for_llm,
                    cap_override=None,  # usa repair_candidate_moves_cap dallo scenario
                )
                kpis_for_llm["candidate_moves"] = candidate_moves

                if log_llm_fn is not None:
                    log_llm_fn(
                        "repair_context",
                        {
                            "gen": int(gen),
                            "candidate_id": int(idx),
                            "budget_left": int(remaining_budget if max_repairs_total > 0 else -1),
                            "before": {"cost": float(cost), "kpis": _numeric_badness_metrics(kpis)},
                            "candidate_moves": candidate_moves,
                        },
                    )

                repair_attempted += 1
                if max_repairs_total > 0:
                    remaining_budget -= 1

                repaired = llm_repair_fn(perm, slabs, scenario, gen, kpis_for_llm)

                if repaired is None or len(repaired) != n:
                    repair_skipped += 1
                    continue

                repaired = repair_hard_constraints(repaired, slabs)
                new_cost, new_kpis = evaluate_permutation(repaired, slabs, process_params, scenario)

                old_hard = float(kpis.get("hard_infeasible", 0.0) or 0.0)
                new_hard = float(new_kpis.get("hard_infeasible", 0.0) or 0.0)

                llm_cfg = scenario.llm
                cost_tol_abs = float(getattr(llm_cfg, "accept_cost_tol_abs", 0.0) or 0.0)
                cost_tol_rel = float(getattr(llm_cfg, "accept_cost_tol_rel", 0.0) or 0.0)
                metric_tol_abs = float(getattr(llm_cfg, "accept_metric_tol_abs", 0.0) or 0.0)

                accept = False
                reason = ""

                if old_hard > 0.0 and new_hard == 0.0:
                    accept = True
                    reason = "fixed_hard_infeasible"
                else:
                    accept, reason = _accept_any_improvement_when_cost_close(
                        cost,
                        kpis,
                        new_cost,
                        new_kpis,
                        cost_tol_abs=cost_tol_abs,
                        cost_tol_rel=cost_tol_rel,
                        metric_tol_abs=metric_tol_abs,
                    )

                if accept:
                    population[idx] = repaired
                    fitnesses[idx] = new_cost
                    repair_accepted += 1
                    if verbose:
                        print(f"[LLM REPAIR] Gen {gen}: ACCEPT idx={idx} {reason} Δcost={new_cost - cost:+.2f}")
                    if new_cost < best_cost:
                        best_perm = repaired.copy()
                        best_cost = new_cost
                        best_kpis = new_kpis
                else:
                    if verbose:
                        print(f"[LLM REPAIR] Gen {gen}: REJECT idx={idx} {reason} Δcost={new_cost - cost:+.2f}")

                if log_llm_fn is not None:
                    log_llm_fn(
                        "repair_result",
                        {
                            "gen": int(gen),
                            "candidate_id": int(idx),
                            "budget_left": int(remaining_budget if max_repairs_total > 0 else -1),
                            "accepted": bool(accept),
                            "reason": str(reason),
                            "before": {"cost": float(cost), "kpis": _numeric_badness_metrics(kpis)},
                            "after": {"cost": float(new_cost), "kpis": _numeric_badness_metrics(new_kpis)},
                        },
                    )

            if verbose:
                bud = remaining_budget if max_repairs_total > 0 else -1
                bud_str = f"{bud}" if bud >= 0 else "unlimited"
                print(
                    f"[LLM REPAIR] Gen {gen}: attempted={repair_attempted}, accepted={repair_accepted}, "
                    f"skipped={repair_skipped}, budget_left={bud_str}"
                )

        do_div = (
            use_llm_diversification
            and llm_diversify_fn is not None
            and diversify_every > 0
            and n_diversity > 0
            and gen > 0
            and (gen % diversify_every == 0)
        )

        if do_div:
            proposals: Population = []

            # ---- GUIDED diversification: prova a passare base_perm/best_kpis/log_fn
            try:
                proposals = (
                    llm_diversify_fn(
                        slabs,
                        n_diversity,
                        scenario,
                        gen,
                        log_fn=log_llm_fn,
                        base_perm=best_perm,
                        best_kpis=best_kpis,
                    )
                    or []
                )
            except TypeError:
                proposals = llm_diversify_fn(slabs, n_diversity, scenario, gen) or []

            div_attempted = len(proposals)

            for cand in proposals:
                if not cand or len(cand) != n:
                    continue

                cand = repair_hard_constraints(cand, slabs)
                cand_cost = evaluate_permutation_cost(cand, slabs, process_params, scenario)

                worst_idx = max(range(pop_size), key=lambda i: fitnesses[i])
                population[worst_idx] = cand
                fitnesses[worst_idx] = cand_cost
                div_injected += 1

                # ---- PROTECT this immigrant so it survives some generations
                if protect_gens > 0:
                    _pool_add_or_update(protected_pool, cand, protect_gens)

                    # >>> CAP ROBUSTA: tieni SOLO gli ultimi protect_pool_cap unici
                    if protect_pool_cap > 0 and len(protected_pool) > protect_pool_cap:
                        protected_pool = _cap_pool_keep_last_unique(protected_pool, protect_pool_cap)

                if cand_cost < best_cost:
                    best_perm = cand.copy()
                    best_cost, best_kpis = evaluate_permutation(best_perm, slabs, process_params, scenario)

            if verbose:
                print(f"[LLM DIV] Gen {gen}: attempted={div_attempted}, injected={div_injected}, protect_gens={protect_gens}")

        pop_best = min(fitnesses)
        pop_avg = mean(fitnesses)
        pop_std = pstdev(fitnesses) if len(fitnesses) > 1 else 0.0

        best_cost_history.append(best_cost)

        budget_left_hist = float(remaining_budget if max_repairs_total > 0 else -1)

        history_rows.append(
            {
                "generation": float(gen),
                "best_global": float(best_cost),
                "pop_best": float(pop_best),
                "pop_avg": float(pop_avg),
                "pop_std": float(pop_std),
                "repair_budget_left": float(budget_left_hist),
                "repair_attempted": float(repair_attempted),
                "repair_accepted": float(repair_accepted),
                "repair_skipped": float(repair_skipped),
                "div_attempted": float(div_attempted),
                "div_injected": float(div_injected),
                "best_weighted_tardiness": float(best_kpis.get("weighted_tardiness", 0.0) or 0.0),
                "best_deadline_violations": float(best_kpis.get("deadline_violations", 0.0) or 0.0),
                "best_post_warmup_width_mono_violations": float(
                    best_kpis.get("post_warmup_width_mono_violations", 0.0) or 0.0
                ),
                "best_width_step_penalty": float(best_kpis.get("width_step_penalty", 0.0) or 0.0),
                "elapsed_seconds": float(time.perf_counter() - t0),
            }
        )

        if len(best_cost_history) > patience:
            prev_best = best_cost_history[-patience]
            improvement = prev_best - best_cost_history[-1]
            if improvement < min_delta:
                if verbose:
                    print(
                        f"[EARLY STOP] Gen {gen}: improvement over last {patience} generations "
                        f"= {improvement:.3f} < {min_delta}"
                    )
                break

        if rel_patience and rel_patience > 0 and len(best_cost_history) > rel_patience:
            prev = best_cost_history[-rel_patience]
            cur = best_cost_history[-1]
            denom = abs(prev) if abs(prev) > 1e-12 else 1.0
            rel_impr = (prev - cur) / denom
            if rel_impr < min_rel_improvement:
                if verbose:
                    print(
                        f"[EARLY STOP - REL] Gen {gen}: relative improvement over last {rel_patience} "
                        f"generations = {rel_impr:.6f} < {min_rel_improvement}"
                    )
                break

        if verbose and (gen % 50 == 0 or gen == max_generations - 1):
            print(f"Gen {gen:4d} | best cost = {best_cost:.3f} | pop_avg = {pop_avg:.3f}")

    return best_perm, best_cost, best_kpis, best_cost_history, history_rows
