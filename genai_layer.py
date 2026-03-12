from __future__ import annotations

import json
import os
import random
import re
from dataclasses import asdict, dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from data_models import Slab, Scenario
from cost_models import WARMUP_LENGTH, WARMUP_GRADES

# main.py passa tipicamente: log_fn(kind: str, payload: dict) -> None
LogFn = Optional[Callable[[str, Dict[str, Any]], None]]


# ----------------------------
# Model client (DeepSeek/OpenAI-compatible)
# ----------------------------

def _get_client():
    """
    Restituisce un client OpenAI-compatible se disponibile, altrimenti None.
    Così il progetto gira anche senza LLM (fallback/skip).
    """
    try:
        # openai>=1.x style
        from openai import OpenAI  # type: ignore
    except Exception:
        return None

    # Supporta endpoint OpenAI-compatible (DeepSeek incluso)
    base_url = (
        os.getenv("OPENAI_BASE_URL", "").strip()
        or os.getenv("DEEPSEEK_BASE_URL", "").strip()
        or "https://api.deepseek.com"
    )
    api_key = os.getenv("OPENAI_API_KEY", "").strip() or os.getenv("DEEPSEEK_API_KEY", "").strip()

    if not api_key:
        return None

    return OpenAI(api_key=api_key, base_url=base_url)


def _call_llm_json(messages: List[Dict[str, str]], *, model: str, temperature: float, max_tokens: int) -> str:
    client = _get_client()
    if client is None:
        raise RuntimeError("LLM client not configured (missing openai lib or API key).")

    resp = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=float(temperature),
        max_tokens=int(max_tokens),
    )
    return resp.choices[0].message.content or ""


# ----------------------------
# Candidate moves
# ----------------------------

@dataclass
class Move:
    """
    Mossa proposta al modello.

    op:
      - {"type":"swap","i":pos_i,"j":pos_j}           posizioni 1-based
      - {"type":"move","from":pos_from,"to":pos_to}  posizioni 1-based, move "insertion"
    """
    id: int
    kind: str
    op: Dict[str, Any]
    description: str
    rationale: str = ""
    expected_effect: Dict[str, Any] = None  # type: ignore

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        if d.get("expected_effect") is None:
            d["expected_effect"] = {}
        return d


def _slab_brief(s: Slab) -> Dict[str, Any]:
    return {
        "index": int(getattr(s, "index", -1)),
        "slab_id": str(getattr(s, "slab_id", "")),
        "grade": str(getattr(s, "grade", "")),
        "width": float(getattr(s, "width", 0.0)),
        "thickness": float(getattr(s, "thickness", 0.0)),
        "deadline_min": (None if getattr(s, "deadline", None) is None else float(getattr(s, "deadline"))),
        "priority_level": (None if getattr(s, "priority_level", None) is None else int(getattr(s, "priority_level"))),
    }


def _get_pos_slab(perm: Sequence[int], slabs: Sequence[Slab], pos1: int) -> Dict[str, Any]:
    # pos1 è 1-based
    idx = perm[pos1 - 1]
    return _slab_brief(slabs[idx])


def _candidate_moves_from_post_warmup_increases(
    perm: Sequence[int],
    slabs: Sequence[Slab],
    kpis_for_llm: Dict[str, Any],
    *,
    start_id: int,
    cap: int,
) -> List[Move]:
    """
    Usa 'post_warmup_increase_pairs' se già presente (preferito),
    altrimenti fa una scansione locale cheap.
    """
    moves: List[Move] = []
    pairs = kpis_for_llm.get("post_warmup_increase_pairs")

    if not isinstance(pairs, list) or not pairs:
        # Fallback scan (cheap)
        pairs = []
        for pos in range(max(WARMUP_LENGTH, 1) + 1, len(perm) + 1):  # pos (1-based) della "curr"
            prev_w = float(slabs[perm[pos - 2]].width)
            cur_w = float(slabs[perm[pos - 1]].width)
            if cur_w > prev_w:
                pairs.append(
                    {
                        "pos": int(pos),
                        "prev": {"width": prev_w, "index": int(perm[pos - 2])},
                        "curr": {"width": cur_w, "index": int(perm[pos - 1])},
                        "delta_width": float(cur_w - prev_w),
                    }
                )

    # Ordina per peggior incremento
    try:
        pairs = sorted(pairs, key=lambda d: float(d.get("delta_width", 0.0)), reverse=True)
    except Exception:
        pass

    mid = start_id
    for p in pairs:
        if len(moves) >= cap:
            break
        pos = int(p.get("pos", 0))
        if pos <= max(WARMUP_LENGTH, 1) or pos > len(perm):
            continue

        # Opzione 1: swap della coppia incriminata (pos-1, pos)
        i = pos - 1
        j = pos
        desc = f"Swap positions {i} and {j} to remove a post-warmup width increase."
        rationale = "Targets a local violation: width[pos] > width[pos-1] after warm-up."
        eff = {
            "targets": ["post_warmup_width_mono_violations", "width_mono_penalty"],
            "pair": {"prev_pos": i, "curr_pos": j},
            "delta_width": float(p.get("delta_width", 0.0)),
            "prev_slab": _get_pos_slab(perm, slabs, i),
            "curr_slab": _get_pos_slab(perm, slabs, j),
        }
        moves.append(
            Move(
                id=mid,
                kind="swap",
                op={"type": "swap", "i": i, "j": j},
                description=desc,
                rationale=rationale,
                expected_effect=eff,
            )
        )
        mid += 1

        if len(moves) >= cap:
            break

        # Opzione 2: push di una posizione (j -> j+1)
        if j < len(perm):
            desc2 = f"Move slab at position {j} to position {j+1} (push later) to smooth decreasing width."
            rationale2 = (
                "If swapping hurts transitions, a small shift later can still remove the increase "
                "while keeping neighborhood similar."
            )
            eff2 = {
                "targets": ["post_warmup_width_mono_violations"],
                "from": j,
                "to": j + 1,
                "slab": _get_pos_slab(perm, slabs, j),
            }
            moves.append(
                Move(
                    id=mid,
                    kind="move",
                    op={"type": "move", "from": j, "to": j + 1},
                    description=desc2,
                    rationale=rationale2,
                    expected_effect=eff2,
                )
            )
            mid += 1

    return moves


def _candidate_moves_from_tardy_slabs(
    perm: Sequence[int],
    slabs: Sequence[Slab],
    kpis_for_llm: Dict[str, Any],
    *,
    start_id: int,
    cap: int,
) -> List[Move]:
    """
    Usa 'top_tardy_slabs_est' (se presente) e propone move bounded verso l'inizio.
    """
    moves: List[Move] = []
    top_tardy = kpis_for_llm.get("top_tardy_slabs_est")
    if not isinstance(top_tardy, list) or not top_tardy:
        return moves

    try:
        top_tardy = sorted(top_tardy, key=lambda r: float(r.get("weighted_tardiness_est", 0.0)), reverse=True)
    except Exception:
        pass

    mid = start_id
    for row in top_tardy:
        if len(moves) >= cap:
            break
        try:
            pos = int(row.get("pos"))
        except Exception:
            continue
        if pos <= 1 or pos > len(perm):
            continue

        # Evita di toccare warm-up salvo necessità
        min_target = max(WARMUP_LENGTH + 1, 2)

        for delta in (3, 5, 8):
            if len(moves) >= cap:
                break
            to_pos = max(min_target, pos - delta)
            if to_pos >= pos:
                continue

            desc = f"Move tardy slab from position {pos} to position {to_pos} (earlier) to reduce tardiness."
            rationale = "Earlier processing reduces completion time and hence tardiness (especially for high priority)."
            eff = {
                "targets": ["weighted_tardiness", "deadline_violations"],
                "from": pos,
                "to": to_pos,
                "tardiness_est_min": float(row.get("tardiness_est_min", 0.0)),
                "weighted_tardiness_est": float(row.get("weighted_tardiness_est", 0.0)),
                "slab": _get_pos_slab(perm, slabs, pos),
            }
            moves.append(
                Move(
                    id=mid,
                    kind="move",
                    op={"type": "move", "from": pos, "to": to_pos},
                    description=desc,
                    rationale=rationale,
                    expected_effect=eff,
                )
            )
            mid += 1

    return moves


def generate_candidate_moves(
    perm: Sequence[int],
    slabs: Sequence[Slab],
    scenario: Scenario,
    kpis_for_llm: Dict[str, Any],
    cap_override: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """
    Genera una lista di mosse (cappata) che l'LLM può scegliere.

    cap_override: se passato, sovrascrive repair_candidate_moves_cap e permette
    di generare più mosse (utile per diversification guidata).
    """
    if cap_override is None:
        cap = int(getattr(scenario.llm, "repair_candidate_moves_cap", 20) or 20)
    else:
        cap = int(cap_override)

    cap = max(5, min(200, cap))

    moves: List[Move] = []
    mid = 1

    moves.extend(
        _candidate_moves_from_post_warmup_increases(
            perm, slabs, kpis_for_llm, start_id=mid, cap=cap
        )
    )
    mid = 1 + len(moves)

    if len(moves) < cap:
        moves.extend(
            _candidate_moves_from_tardy_slabs(
                perm, slabs, kpis_for_llm, start_id=mid, cap=(cap - len(moves))
            )
        )

    # Dedup per op
    seen = set()
    uniq: List[Move] = []
    for m in moves:
        key = (m.op.get("type"), m.op.get("i"), m.op.get("j"), m.op.get("from"), m.op.get("to"))
        if key in seen:
            continue
        seen.add(key)
        uniq.append(m)

    return [m.to_dict() for m in uniq[:cap]]


# ----------------------------
# Apply moves
# ----------------------------

def _apply_swap(perm: List[int], i: int, j: int) -> List[int]:
    n = len(perm)
    if not (1 <= i <= n and 1 <= j <= n):
        raise ValueError("swap positions out of range")
    if i == j:
        return perm[:]
    out = perm[:]
    out[i - 1], out[j - 1] = out[j - 1], out[i - 1]
    return out


def _apply_move(perm: List[int], pos_from: int, pos_to: int) -> List[int]:
    n = len(perm)
    if not (1 <= pos_from <= n and 1 <= pos_to <= n):
        raise ValueError("move positions out of range")
    if pos_from == pos_to:
        return perm[:]
    out = perm[:]
    x = out.pop(pos_from - 1)
    out.insert(pos_to - 1, x)
    return out


def apply_selected_moves(
    perm: Sequence[int],
    selected_move_ids: Sequence[int],
    candidate_moves: Sequence[Dict[str, Any]],
    *,
    max_moves: int,
) -> Tuple[Optional[List[int]], Dict[str, Any]]:
    """
    Ritorna (new_perm oppure None, meta).
    None significa: nessuna mossa applicata (ids vuoti o invalidi o errori).
    """
    max_moves = max(1, int(max_moves))

    move_by_id: Dict[int, Dict[str, Any]] = {}
    for m in candidate_moves:
        try:
            mid = int(m.get("id"))
        except Exception:
            continue
        move_by_id[mid] = m

    applied: List[Dict[str, Any]] = []
    out = list(perm)

    for raw_id in list(selected_move_ids)[:max_moves]:
        try:
            mid = int(raw_id)
        except Exception:
            continue
        m = move_by_id.get(mid)
        if not m:
            continue

        op = m.get("op") or {}
        typ = op.get("type")
        try:
            if typ == "swap":
                i = int(op.get("i"))
                j = int(op.get("j"))
                out = _apply_swap(out, i, j)
                applied.append({"id": mid, "op": op, "desc": m.get("description", "")})
            elif typ == "move":
                pf = int(op.get("from"))
                pt = int(op.get("to"))
                out = _apply_move(out, pf, pt)
                applied.append({"id": mid, "op": op, "desc": m.get("description", "")})
            else:
                continue
        except Exception as e:
            applied.append({"id": mid, "op": op, "error": str(e)})

    meta = {"applied_moves": applied, "n_applied": len([a for a in applied if "error" not in a])}
    if meta["n_applied"] <= 0:
        return None, meta
    return out, meta


# ----------------------------
# JSON parsing helper
# ----------------------------

_JSON_RE = re.compile(r"\{.*\}", re.DOTALL)


def _extract_first_json_object(text: str) -> Optional[Dict[str, Any]]:
    """
    Estrae il primo oggetto JSON da una risposta “sporca” (code fences, testo extra, ecc.).
    """
    if not text:
        return None

    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)

    m = _JSON_RE.search(cleaned)
    if not m:
        return None

    blob = m.group(0)
    try:
        return json.loads(blob)
    except Exception:
        # Last resort: spesso LLM usa single-quote
        try:
            blob2 = blob.replace("'", '"')
            return json.loads(blob2)
        except Exception:
            return None


def _selected_ids_from_payload(obj: Dict[str, Any]) -> List[int]:
    for key in ("selected_move_ids", "move_ids", "selected_ids"):
        v = obj.get(key)
        if isinstance(v, list):
            out: List[int] = []
            for x in v:
                try:
                    out.append(int(x))
                except Exception:
                    continue
            return out
    return []


def _plan_list_from_payload(obj: Dict[str, Any]) -> List[Dict[str, Any]]:
    """
    Per diversification guidata: payload tipo {plans:[{selected_move_ids:[...], ...}, ...]}
    """
    v = obj.get("plans")
    if isinstance(v, list):
        out: List[Dict[str, Any]] = []
        for p in v:
            if isinstance(p, dict):
                out.append(p)
        return out
    return []


# ----------------------------
# Helpers for guided diversification
# ----------------------------

def _perm_similarity_poswise(a: Sequence[int], b: Sequence[int]) -> float:
    """
    Similarità semplice: frazione di posizioni identiche.
    1.0 = identiche, 0.0 = completamente diverse (poswise).
    """
    if not a or not b or len(a) != len(b):
        return 0.0
    same = 0
    for i in range(len(a)):
        if a[i] == b[i]:
            same += 1
    return float(same) / float(len(a))


def _diversification_focus_from_kpis(kpis: Dict[str, Any]) -> str:
    """
    Produce una stringa "focus" per guidare il LLM.
    """
    try:
        dv = int(float(kpis.get("deadline_violations", 0) or 0))
    except Exception:
        dv = 0
    try:
        wt = float(kpis.get("weighted_tardiness", 0.0) or 0.0)
    except Exception:
        wt = 0.0
    try:
        post_mono = int(float(kpis.get("post_warmup_width_mono_violations", 0) or 0))
    except Exception:
        post_mono = 0

    if dv > 0 or wt > 0:
        return "Reduce tardiness and deadline violations (pull selected tardy slabs earlier without breaking warm-up)."
    if post_mono > 0:
        return "Fix post-warmup decreasing-width violations by smoothing local inversions after warm-up."
    return "Explore alternative rolling-unit structure while keeping warm-up plausible and transitions smooth."


def _fallback_guided_from_moves(
    base_perm: Sequence[int],
    candidate_moves: List[Dict[str, Any]],
    *,
    n_schedules: int,
) -> List[List[int]]:
    """
    Fallback deterministico: crea varianti applicando singole mosse (una per variante).
    """
    out: List[List[int]] = []
    for m in candidate_moves:
        if len(out) >= n_schedules:
            break
        try:
            mid = int(m.get("id"))
        except Exception:
            continue
        new_perm, meta = apply_selected_moves(base_perm, [mid], candidate_moves, max_moves=1)
        if new_perm is None:
            continue
        out.append(new_perm)
    return out


def llm_diversify_guided_population(
    slabs: List[Slab],
    n_schedules: int,
    scenario: Scenario,
    generation: int,
    *,
    base_perm: Sequence[int],
    best_kpis: Dict[str, Any],
    log_fn: LogFn = None,
) -> List[List[int]]:
    """
    Diversification GUIDATA: parte da base_perm (tipicamente il best attuale),
    genera candidate moves più ampie, chiede al LLM più "piani" (set di move IDs),
    e produce permutazioni candidate come varianti mirate (non casuali).
    """
    n = len(slabs)
    n_schedules = max(1, int(n_schedules))

    # Config guided
    cap_moves = int(getattr(scenario.llm, "diversify_candidate_moves_cap", 60) or 60)
    cap_moves = max(10, min(200, cap_moves))

    max_moves_per_plan = int(getattr(scenario.llm, "diversify_max_moves_per_plan", 6) or 6)
    max_moves_per_plan = max(1, min(12, max_moves_per_plan))

    similarity_max = float(getattr(scenario.llm, "diversify_similarity_max", 0.985) or 0.985)
    similarity_max = max(0.5, min(0.9999, similarity_max))

    prompt_compact = bool(getattr(scenario.llm, "prompt_compact", True))

    # LLM params
    model = str(getattr(scenario.llm, "model", "") or os.getenv("LLM_MODEL", "") or "deepseek-chat")
    temp = float(getattr(scenario.llm, "temperature", 0.35) or 0.35)
    max_tokens = int(getattr(scenario.llm, "max_tokens", 1400) or 1400)

    focus = _diversification_focus_from_kpis(best_kpis)

    # Candidate moves più ricche del repair
    kpis_for_llm = dict(best_kpis or {})
    candidate_moves = generate_candidate_moves(base_perm, slabs, scenario, kpis_for_llm, cap_override=cap_moves)

    # contesto locale: posizioni toccate dalle mosse principali
    context_positions: List[int] = []
    for m in candidate_moves[: min(len(candidate_moves), 20)]:
        op = (m.get("op") or {})
        if op.get("type") == "swap":
            context_positions.extend([int(op.get("i", 0)), int(op.get("j", 0))])
        elif op.get("type") == "move":
            context_positions.extend([int(op.get("from", 0)), int(op.get("to", 0))])

    context_positions = [p for p in context_positions if 1 <= p <= len(base_perm)]
    context_positions = sorted(set(context_positions))

    schedule_context = []
    if not prompt_compact:
        for p in context_positions[:60]:
            schedule_context.append({"pos": p, "slab": _get_pos_slab(base_perm, slabs, p)})
    else:
        for p in context_positions[:40]:
            s = _get_pos_slab(base_perm, slabs, p)
            schedule_context.append(
                {
                    "pos": p,
                    "index": s["index"],
                    "slab_id": s["slab_id"],
                    "grade": s["grade"],
                    "width": s["width"],
                    "deadline_min": s["deadline_min"],
                    "priority_level": s["priority_level"],
                }
            )

    # KPI subset (solo ciò che serve)
    kpi_keys = [
        "total_cost",
        "weighted_tardiness",
        "deadline_violations",
        "post_warmup_width_mono_violations",
        "warmup_width_mono_violations",
        "width_step_penalty",
        "thickness_penalty",
        "grade_change_penalty",
        "temperature_penalty",
        "hard_infeasible",
    ]
    kpis_small = {k: best_kpis.get(k) for k in kpi_keys if k in best_kpis}

    payload = {
        "task": "diversify_guided_population",
        "generation": int(generation),
        "n_schedules": int(n_schedules),
        "n_slabs": int(n),
        "warmup_length": int(WARMUP_LENGTH),
        "focus": focus,
        "kpis": kpis_small,
        "schedule_context": schedule_context,
        "candidate_moves": candidate_moves,
        "instruction": (
            "Return ONLY JSON.\n"
            "Goal: propose multiple DIVERSE plans (each plan is a set of candidate move IDs) to create alternative schedules.\n"
            f"Create at least {n_schedules} plans if possible.\n"
            f"Each plan must select 1..{max_moves_per_plan} move IDs.\n"
            "Plans should be meaningfully different from each other (not just reordering IDs), and should target the 'focus'.\n"
            "Output format:\n"
            "{plans:[{selected_move_ids:[...], why:'...'}, ...]}\n"
        ),
    }

    if log_fn:
        log_fn(
            "llm_div_guided_request",
            {
                "generation": int(generation),
                "n_schedules": int(n_schedules),
                "focus": focus,
                "n_candidate_moves": len(candidate_moves),
                "max_moves_per_plan": int(max_moves_per_plan),
                "similarity_max": float(similarity_max),
            },
        )

    # Call model
    raw = ""
    try:
        raw = _call_llm_json(
            messages=[
                {"role": "system", "content": "You are an optimizer assistant. Output must be valid JSON only."},
                {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
            ],
            model=model,
            temperature=temp,
            max_tokens=max_tokens,
        )
    except Exception as e:
        if log_fn:
            log_fn("llm_div_guided_error", {"generation": int(generation), "error": str(e)})
        # fallback: genera varianti applicando singole mosse
        fb = _fallback_guided_from_moves(base_perm, candidate_moves, n_schedules=n_schedules)
        return fb[:n_schedules]

    obj = _extract_first_json_object(raw) or {}
    plans = _plan_list_from_payload(obj)

    if log_fn:
        log_fn(
            "llm_div_guided_response",
            {"generation": int(generation), "raw": raw[:4000], "n_plans": len(plans)},
        )

    # Se piani non parsabili: fallback deterministico
    if not plans:
        fb = _fallback_guided_from_moves(base_perm, candidate_moves, n_schedules=n_schedules)
        return fb[:n_schedules]

    # Applica piani -> permutazioni
    out: List[List[int]] = []
    seen_sig = set()

    for p in plans:
        if len(out) >= n_schedules:
            break
        sel = _selected_ids_from_payload(p)
        if not sel:
            continue

        new_perm, meta = apply_selected_moves(base_perm, sel, candidate_moves, max_moves=max_moves_per_plan)
        if new_perm is None:
            continue

        # Filtra: deve essere una permutazione valida
        if len(new_perm) != n:
            continue
        if len(set(new_perm)) != n:
            continue

        # Filtra: non troppo simile al base (altrimenti non è diversification)
        sim = _perm_similarity_poswise(base_perm, new_perm)
        if sim >= similarity_max:
            continue

        sig = tuple(new_perm)
        if sig in seen_sig:
            continue
        seen_sig.add(sig)
        out.append(new_perm)

        if log_fn:
            log_fn(
                "llm_div_guided_apply",
                {
                    "generation": int(generation),
                    "selected_move_ids": sel[: max_moves_per_plan],
                    "n_applied": int(meta.get("n_applied", 0)),
                    "similarity_to_base": float(sim),
                },
            )

    # Se ne abbiamo troppo poche, completa con fallback "1 mossa"
    if len(out) < n_schedules:
        fb = _fallback_guided_from_moves(base_perm, candidate_moves, n_schedules=(n_schedules - len(out)))
        for cand in fb:
            if len(out) >= n_schedules:
                break
            sim = _perm_similarity_poswise(base_perm, cand)
            if sim >= similarity_max:
                continue
            sig = tuple(cand)
            if sig in seen_sig:
                continue
            seen_sig.add(sig)
            out.append(cand)

    return out[:n_schedules]


# ----------------------------
# Public API (usata da main.py e ga_core.py)
# ----------------------------

def llm_init_population(
    slabs: List[Slab],
    n_schedules: int,
    scenario: Scenario,
    generation: int = 0,
    log_fn: LogFn = None,
) -> List[List[int]]:
    """
    Generazione opzionale di schedule iniziali.
    Se non configurato l'LLM, ritorna [] (il GA userà random init).
    """
    n = len(slabs)
    n_schedules = max(1, int(n_schedules))

    model = str(getattr(scenario.llm, "model", "") or os.getenv("LLM_MODEL", "") or "deepseek-chat")
    temp = float(getattr(scenario.llm, "temperature", 0.2) or 0.2)
    max_tokens = int(getattr(scenario.llm, "max_tokens", 1200) or 1200)

    slab_list = [
        {"index": int(s.index), "grade": s.grade, "width": float(s.width), "thickness": float(s.thickness)}
        for s in slabs
    ]

    payload = {
        "task": "init_population",
        "generation": int(generation),
        "n_schedules": int(n_schedules),
        "n_slabs": int(n),
        "warmup_length": int(WARMUP_LENGTH),
        "warmup_grades": list(WARMUP_GRADES),
        "slabs": slab_list[: min(len(slab_list), 200)],
        "instruction": (
            "Return ONLY JSON: {schedules:[[...],[...],...]} where each schedule is a permutation "
            "of 0..n-1 (each index exactly once). Prefer: warm-up grades early and widths non-decreasing in first warm-up block."
        ),
    }

    if log_fn:
        log_fn("llm_init_request", {"generation": int(generation), "n_schedules": int(n_schedules)})

    try:
        raw = _call_llm_json(
            messages=[
                {"role": "system", "content": "You are an optimizer assistant. Output must be valid JSON only."},
                {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
            ],
            model=model,
            temperature=temp,
            max_tokens=max_tokens,
        )
    except Exception as e:
        if log_fn:
            log_fn("llm_init_error", {"error": str(e)})
        return []

    obj = _extract_first_json_object(raw) or {}
    schedules = obj.get("schedules", [])
    out: List[List[int]] = []

    if isinstance(schedules, list):
        for sched in schedules:
            if not isinstance(sched, list):
                continue
            cleaned: List[int] = []
            seen = set()
            for x in sched:
                try:
                    xi = int(x)
                except Exception:
                    continue
                if 0 <= xi < n and xi not in seen:
                    seen.add(xi)
                    cleaned.append(xi)
            if len(cleaned) == n:
                out.append(cleaned)

    if log_fn:
        log_fn("llm_init_response", {"raw": raw[:4000], "n_valid": len(out)})

    return out[:n_schedules]


def llm_diversify_population(
    slabs: List[Slab],
    n_schedules: int,
    scenario: Scenario,
    generation: int,
    log_fn: LogFn = None,
) -> List[List[int]]:
    """
    Generazione opzionale di schedule diverse (injection per diversificazione).
    Versione "random-ish" (legacy).
    """
    n = len(slabs)
    n_schedules = max(1, int(n_schedules))

    model = str(getattr(scenario.llm, "model", "") or os.getenv("LLM_MODEL", "") or "deepseek-chat")
    temp = float(getattr(scenario.llm, "temperature", 0.4) or 0.4)
    max_tokens = int(getattr(scenario.llm, "max_tokens", 1200) or 1200)

    slab_list = [
        {"index": int(s.index), "grade": s.grade, "width": float(s.width), "thickness": float(s.thickness)}
        for s in slabs
    ]

    payload = {
        "task": "diversify_population",
        "generation": int(generation),
        "n_schedules": int(n_schedules),
        "n_slabs": int(n),
        "slabs": slab_list[: min(len(slab_list), 200)],
        "instruction": (
            "Return ONLY JSON: {schedules:[[...],[...],...]} permutations of 0..n-1. "
            "Aim for diversity: different grade/width grouping strategies while keeping warm-up constraints plausible."
        ),
    }

    if log_fn:
        log_fn("llm_div_request", {"generation": int(generation), "n_schedules": int(n_schedules)})

    try:
        raw = _call_llm_json(
            messages=[
                {"role": "system", "content": "You are an optimizer assistant. Output must be valid JSON only."},
                {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
            ],
            model=model,
            temperature=temp,
            max_tokens=max_tokens,
        )
    except Exception as e:
        if log_fn:
            log_fn("llm_div_error", {"error": str(e)})
        return []

    obj = _extract_first_json_object(raw) or {}
    schedules = obj.get("schedules", [])
    out: List[List[int]] = []

    if isinstance(schedules, list):
        for sched in schedules:
            if not isinstance(sched, list):
                continue
            cleaned: List[int] = []
            seen = set()
            for x in sched:
                try:
                    xi = int(x)
                except Exception:
                    continue
                if 0 <= xi < n and xi not in seen:
                    seen.add(xi)
                    cleaned.append(xi)
            if len(cleaned) == n:
                out.append(cleaned)

    if log_fn:
        log_fn("llm_div_response", {"raw": raw[:4000], "n_valid": len(out)})

    return out[:n_schedules]


def llm_repair_schedule(
    perm: List[int],
    slabs: List[Slab],
    scenario: Scenario,
    generation: int,
    kpis_for_llm: Optional[Dict[str, Any]] = None,
    log_fn: LogFn = None,
) -> Optional[List[int]]:
    """
    Repair LLM-guidato.

    Questo layer NON valuta il costo. Fa:
      1) genera candidate_moves (automatiche)
      2) chiede all'LLM di selezionare fino a repair_max_moves_per_call ID
      3) applica le mosse e ritorna la nuova permutazione (oppure None)

    Il GA core poi valuta cost/KPI e decide accettazione/rigetto.
    """
    n = len(slabs)
    if n <= 1:
        return None

    kpis_for_llm = dict(kpis_for_llm or {})

    candidate_moves = generate_candidate_moves(perm, slabs, scenario, kpis_for_llm)
    kpis_for_llm["candidate_moves"] = candidate_moves  # utile anche per logging esterno

    max_moves = int(getattr(scenario.llm, "repair_max_moves_per_call", 2) or 2)
    max_moves = max(1, min(10, max_moves))

    prompt_compact = bool(getattr(scenario.llm, "prompt_compact", True))

    kpi_keys = [
        "weighted_tardiness",
        "deadline_violations",
        "post_warmup_width_mono_violations",
        "warmup_width_mono_violations",
        "width_step_penalty",
        "thickness_penalty",
        "grade_change_penalty",
        "temperature_penalty",
        "hard_infeasible",
    ]
    kpis_small = {k: kpis_for_llm.get(k) for k in kpi_keys if k in kpis_for_llm}

    # contesto locale attorno alle mosse proposte
    context_positions: List[int] = []
    for m in candidate_moves[: min(len(candidate_moves), 12)]:
        op = (m.get("op") or {})
        if op.get("type") == "swap":
            context_positions.extend([int(op.get("i", 0)), int(op.get("j", 0))])
        elif op.get("type") == "move":
            context_positions.extend([int(op.get("from", 0)), int(op.get("to", 0))])

    context_positions = [p for p in context_positions if 1 <= p <= len(perm)]
    context_positions = sorted(set(context_positions))

    schedule_context = []
    if not prompt_compact:
        for p in context_positions[:40]:
            schedule_context.append({"pos": p, "slab": _get_pos_slab(perm, slabs, p)})
    else:
        for p in context_positions[:30]:
            s = _get_pos_slab(perm, slabs, p)
            schedule_context.append(
                {
                    "pos": p,
                    "index": s["index"],
                    "slab_id": s["slab_id"],
                    "grade": s["grade"],
                    "width": s["width"],
                    "deadline_min": s["deadline_min"],
                    "priority_level": s["priority_level"],
                }
            )

    payload = {
        "task": "repair_schedule",
        "generation": int(generation),
        "n_slabs": int(n),
        "warmup_length": int(WARMUP_LENGTH),
        "kpis": kpis_small,
        "schedule_context": schedule_context,
        "candidate_moves": candidate_moves,
        "instruction": (
            f"Choose up to {max_moves} move IDs that most improve ANY KPI (violations/penalties/tardiness) "
            "while avoiding cost increases if possible. "
            "Return ONLY JSON: {selected_move_ids:[...], why:'...', risk:'...', confidence:0..1}. "
            "If no move seems beneficial, return {selected_move_ids:[]}."
        ),
    }

    model = str(getattr(scenario.llm, "model", "") or os.getenv("LLM_MODEL", "") or "deepseek-chat")
    temp = float(getattr(scenario.llm, "temperature", 0.2) or 0.2)
    max_tokens = int(getattr(scenario.llm, "max_tokens", 1200) or 1200)

    if log_fn:
        log_fn(
            "llm_repair_request",
            {
                "generation": int(generation),
                "kpis": kpis_small,
                "n_candidate_moves": len(candidate_moves),
                "max_moves": int(max_moves),
            },
        )

    # ---- call model
    try:
        raw = _call_llm_json(
            messages=[
                {"role": "system", "content": "You are an optimizer assistant. Output must be valid JSON only."},
                {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
            ],
            model=model,
            temperature=temp,
            max_tokens=max_tokens,
        )
    except Exception as e:
        if log_fn:
            log_fn("llm_repair_error", {"generation": int(generation), "error": str(e)})

        # fallback deterministico: applica 1 mossa "più ovvia"
        if bool(getattr(scenario.llm, "repair_fallback_greedy", True)) and candidate_moves:
            new_perm, meta = apply_selected_moves(
                perm, [int(candidate_moves[0]["id"])], candidate_moves, max_moves=1
            )
            if log_fn:
                log_fn("llm_repair_fallback", {"generation": int(generation), **meta})
            return new_perm

        return None

    parsed = _extract_first_json_object(raw)
    if parsed is None:
        if log_fn:
            log_fn("llm_repair_unparseable", {"generation": int(generation), "raw": raw[:4000]})

        if bool(getattr(scenario.llm, "repair_fallback_greedy", True)) and candidate_moves:
            new_perm, meta = apply_selected_moves(
                perm, [int(candidate_moves[0]["id"])], candidate_moves, max_moves=1
            )
            if log_fn:
                log_fn("llm_repair_fallback", {"generation": int(generation), **meta})
            return new_perm

        return None

    selected_ids = _selected_ids_from_payload(parsed)

    if log_fn:
        log_fn(
            "llm_repair_response",
            {
                "generation": int(generation),
                "raw": raw[:4000],
                "parsed": parsed,
                "selected_move_ids": selected_ids,
            },
        )

    if not selected_ids:
        # modello non ha selezionato mosse -> fallback 1 mossa
        if bool(getattr(scenario.llm, "repair_fallback_greedy", True)) and candidate_moves:
            new_perm, meta = apply_selected_moves(
                perm, [int(candidate_moves[0]["id"])], candidate_moves, max_moves=1
            )
            if log_fn:
                log_fn("llm_repair_fallback", {"generation": int(generation), **meta})
            return new_perm
        return None

    new_perm, meta = apply_selected_moves(perm, selected_ids, candidate_moves, max_moves=max_moves)
    if log_fn:
        log_fn("llm_repair_apply", {"generation": int(generation), **meta})

    return new_perm


# ----------------------------
# Compatibility stubs for main.py (interactive mode)
# ----------------------------

def propose_new_schedules(
    slabs: List[Slab],
    n_schedules: int,
    scenario: Scenario,
    generation: int,
    log_fn: LogFn = None,
    base_perm: Optional[Sequence[int]] = None,
    best_kpis: Optional[Dict[str, Any]] = None,
) -> List[List[int]]:
    """
    Diversification entry point (compatibile con vecchie chiamate).
    Se diversify_guided=True e base_perm+best_kpis sono presenti -> guided.
    Altrimenti -> llm_diversify_population (legacy).
    """
    guided = bool(getattr(scenario.llm, "diversify_guided", False))
    if guided and base_perm is not None and best_kpis is not None:
        return llm_diversify_guided_population(
            slabs,
            n_schedules,
            scenario,
            generation,
            base_perm=base_perm,
            best_kpis=best_kpis,
            log_fn=log_fn,
        )
    return llm_diversify_population(slabs, n_schedules, scenario, generation, log_fn=log_fn)


def explain_schedule_deterministic(sequence: List[Slab], kpis: Dict[str, Any], scenario: Scenario) -> str:
    # Minimal deterministic explanation (safe fallback)
    total_cost = float(kpis.get("total_cost", 0.0) or 0.0)
    hard = int(float(kpis.get("hard_infeasible", 0.0) or 0.0))
    wt = float(kpis.get("weighted_tardiness", 0.0) or 0.0)
    dv = int(float(kpis.get("deadline_violations", 0.0) or 0.0))
    post_mono = int(float(kpis.get("post_warmup_width_mono_violations", 0.0) or 0.0))
    return (
        f"Schedule summary: total_cost={total_cost:.2f}, hard_infeasible={hard}, "
        f"weighted_tardiness={wt:.2f}, deadline_violations={dv}, "
        f"post_warmup_width_mono_violations={post_mono}."
    )

def apply_operator_request_with_llm(
    perm: List[int],
    slabs: List[Slab],
    scenario: Scenario,
    operator_request: str,
    log_fn: LogFn = None,
) -> Tuple[List[int], Dict[str, Any]]:
    """
    Applica una richiesta dell'operatore (testo naturale) proponendo una piccola
    sequenza di mosse locali (swap/move) selezionate dall'LLM tra candidate_moves.

    Ritorna: (new_perm, meta). Se non applica nulla, ritorna (perm_originale, meta).
    """

    meta: Dict[str, Any] = {"used_llm": False, "operator_request": operator_request}

    if not operator_request or not operator_request.strip():
        meta["reason"] = "empty_request"
        return list(perm), meta

    n = len(slabs)
    if n <= 1:
        meta["reason"] = "too_few_slabs"
        return list(perm), meta

    # --- Always have deterministic fallback: no crash, no change.
    base_perm = list(perm)

    # Candidate moves (riuso della tua logica)
    # Nota: qui non abbiamo KPI aggiornati; comunque generate_candidate_moves lavora anche con dict vuoto.
    kpis_for_llm: Dict[str, Any] = {}
    candidate_moves = generate_candidate_moves(base_perm, slabs, scenario, kpis_for_llm)

    if not candidate_moves:
        meta["reason"] = "no_candidate_moves"
        return base_perm, meta

    # Quante mosse massimo in una singola richiesta
    max_moves = int(getattr(scenario.llm, "repair_max_moves_per_call", 2) or 2)
    max_moves = max(1, min(10, max_moves))

    # Contesto locale attorno alle mosse proposte (come llm_repair_schedule)
    prompt_compact = bool(getattr(scenario.llm, "prompt_compact", True))

    context_positions: List[int] = []
    for m in candidate_moves[: min(len(candidate_moves), 14)]:
        op = (m.get("op") or {})
        if op.get("type") == "swap":
            context_positions.extend([int(op.get("i", 0)), int(op.get("j", 0))])
        elif op.get("type") == "move":
            context_positions.extend([int(op.get("from", 0)), int(op.get("to", 0))])

    context_positions = [p for p in context_positions if 1 <= p <= len(base_perm)]
    context_positions = sorted(set(context_positions))

    schedule_context = []
    if not prompt_compact:
        for p in context_positions[:40]:
            schedule_context.append({"pos": p, "slab": _get_pos_slab(base_perm, slabs, p)})
    else:
        for p in context_positions[:30]:
            s = _get_pos_slab(base_perm, slabs, p)
            schedule_context.append(
                {
                    "pos": p,
                    "index": s["index"],
                    "slab_id": s["slab_id"],
                    "grade": s["grade"],
                    "width": s["width"],
                    "deadline_min": s["deadline_min"],
                    "priority_level": s["priority_level"],
                }
            )

    payload = {
        "task": "operator_modify_schedule",
        "n_slabs": int(n),
        "warmup_length": int(WARMUP_LENGTH),
        "warmup_grades_allowed": sorted(list(WARMUP_GRADES)),
        "operator_request": operator_request.strip(),
        "notes_on_rules": (
            "Decision variable is the slab permutation. "
            "Warm-up widths must be non-decreasing; after warm-up widths should be non-increasing. "
            "Warm-up grades should respect warm-up grade placement rules."
        ),
        "schedule_context": schedule_context,
        "candidate_moves": candidate_moves,
        "instruction": (
            f"Select up to {max_moves} candidate move IDs that best satisfy the operator request. "
            "Prefer small/local edits; avoid breaking warm-up structure and width monotonicity rules. "
            "Return ONLY JSON: {selected_move_ids:[...], why:'...', risk:'...', confidence:0..1}. "
            "If none is suitable, return {selected_move_ids:[]}."
        ),
    }

    # --- LLM call (se configurato), altrimenti no-change
    try:
        client = _get_client()
        if client is None:
            meta["reason"] = "llm_client_not_configured"
            return base_perm, meta
    except Exception as e:
        meta["reason"] = "llm_client_error"
        meta["error"] = str(e)
        return base_perm, meta

    model = str(getattr(scenario.llm, "model", "") or os.getenv("LLM_MODEL", "") or "deepseek-chat")
    temp = float(getattr(scenario.llm, "temperature", 0.2) or 0.2)
    max_tokens = int(getattr(scenario.llm, "max_tokens", 1200) or 1200)

    if log_fn:
        log_fn("llm_operator_modify_request", {"model": model, "max_moves": max_moves, "req": operator_request[:200]})

    try:
        raw = _call_llm_json(
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You assist a production planner for reheating furnace + hot strip mill sequencing. "
                        "You must choose move IDs only; do not fabricate data."
                    ),
                },
                {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
            ],
            model=model,
            temperature=temp,
            max_tokens=max_tokens,
        )
    except Exception as e:
        meta["reason"] = "llm_call_failed"
        meta["error"] = str(e)
        return base_perm, meta

    meta["used_llm"] = True
    meta["raw_response"] = (raw or "")[:2000]

    obj = _extract_first_json_object(raw or "")
    if not isinstance(obj, dict):
        meta["reason"] = "llm_no_json"
        return base_perm, meta

    selected_ids = _selected_ids_from_payload(obj)
    meta["selected_move_ids"] = selected_ids
    meta["why"] = obj.get("why")
    meta["risk"] = obj.get("risk")
    meta["confidence"] = obj.get("confidence")

    if not selected_ids:
        meta["reason"] = "llm_selected_empty"
        return base_perm, meta

    new_perm, apply_meta = apply_selected_moves(
        base_perm,
        selected_ids,
        candidate_moves,
        max_moves=max_moves,
    )
    meta.update(apply_meta)

    if new_perm is None:
        meta["reason"] = "no_move_applied"
        return base_perm, meta

    # Validazione base: permutazione completa e unica
    if len(new_perm) != n or len(set(new_perm)) != n:
        meta["reason"] = "invalid_permutation_after_moves"
        return base_perm, meta

    return new_perm, meta


def explain_schedule_with_llm(
    sequence: List[Slab],
    kpis: Dict[str, Any],
    scenario: Scenario,
    log_fn: LogFn = None
) -> str:
    """
    Produce an operator-facing explanation for the best schedule.
    If no LLM client is configured (missing key/lib), falls back to deterministic explanation.
    """

    # --- always-available deterministic fallback
    fallback = explain_schedule_deterministic(sequence, kpis, scenario)

    # If no LLM configured, do not try.
    try:
        client = _get_client()
        if client is None:
            if log_fn:
                log_fn("llm_explain_skip", {"reason": "llm_client_not_configured"})
            return fallback
    except Exception:
        return fallback

    n = len(sequence)
    warmup_len = int(WARMUP_LENGTH)
    warmup = sequence[:warmup_len]
    post = sequence[warmup_len:]

    # --- Extract KPIs we want to show (only if present)
    kpi_keys = [
        "total_cost",
        "hard_infeasible",
        "weighted_tardiness",
        "deadline_violations",
        "warmup_width_mono_violations",
        "post_warmup_width_mono_violations",
        "dwell_time_penalty",
        "capacity_penalty",
        "width_step_penalty",
        "thickness_penalty",
        "grade_change_penalty",
        "temperature_penalty",
        "energy_cost",
        "makespan",
    ]
    kpis_small = {k: kpis.get(k) for k in kpi_keys if k in kpis}

    # --- Local diagnostics computed from the sequence (doesn't require cost model internals)
    widths = [float(s.width) for s in sequence]
    grades = [str(s.grade) for s in sequence]

    # Warm-up non-decreasing violations (width decreases inside warm-up)
    warmup_decrease_pairs = []
    for i in range(1, min(warmup_len, n)):
        if widths[i] < widths[i - 1]:
            warmup_decrease_pairs.append(
                {"pos_prev": i, "pos": i + 1, "w_prev": widths[i - 1], "w": widths[i], "delta": widths[i] - widths[i - 1]}
            )

    # Post warm-up non-increasing violations (width increases after warm-up)
    post_increase_pairs = []
    for i in range(max(1, warmup_len), n):
        if widths[i] > widths[i - 1]:
            post_increase_pairs.append(
                {"pos_prev": i, "pos": i + 1, "w_prev": widths[i - 1], "w": widths[i], "delta": widths[i] - widths[i - 1]}
            )

    # Biggest width jumps (absolute), useful for operator attention
    width_jumps = []
    for i in range(1, n):
        d = widths[i] - widths[i - 1]
        width_jumps.append({"pos_prev": i, "pos": i + 1, "w_prev": widths[i - 1], "w": widths[i], "delta": d, "abs_delta": abs(d)})
    width_jumps.sort(key=lambda x: x["abs_delta"], reverse=True)

    # Grade changes count and notable segments (lightweight)
    grade_changes = 0
    for i in range(1, n):
        if grades[i] != grades[i - 1]:
            grade_changes += 1

    # Due-date highlights: earliest deadlines with their positions (if present)
    due_list = []
    for pos, s in enumerate(sequence, start=1):
        if getattr(s, "deadline", None) is not None:
            due_list.append(
                {
                    "pos": pos,
                    "slab_id": s.slab_id,
                    "grade": s.grade,
                    "width": float(s.width),
                    "deadline_min": float(s.deadline),
                    "priority_level": (None if s.priority_level is None else int(s.priority_level)),
                }
            )
    due_list.sort(key=lambda x: x["deadline_min"])
    due_head = due_list[:8]

    # Compact schedule “header” (first warm-up and first post-warm-up slabs)
    warmup_preview = [
        {"pos": i + 1, "slab_id": s.slab_id, "grade": s.grade, "width": float(s.width), "thickness": float(s.thickness)}
        for i, s in enumerate(warmup[:min(len(warmup), 10)])
    ]
    post_preview = [
        {"pos": warmup_len + i + 1, "slab_id": s.slab_id, "grade": s.grade, "width": float(s.width), "thickness": float(s.thickness)}
        for i, s in enumerate(post[:min(len(post), 10)])
    ]

    payload = {
        "task": "explain_best_schedule",
        "n_slabs": int(n),
        "warmup_length": int(warmup_len),
        "warmup_grades_allowed": sorted(list(WARMUP_GRADES)),
        "kpis": kpis_small,
        "derived_diagnostics": {
            "grade_changes_count": int(grade_changes),
            "warmup_width_decrease_pairs": warmup_decrease_pairs[:8],
            "post_warmup_width_increase_pairs": post_increase_pairs[:8],
            "largest_width_jumps": width_jumps[:8],
            "earliest_due_slabs": due_head,
        },
        "schedule_preview": {
            "warmup_first_rows": warmup_preview,
            "post_warmup_first_rows": post_preview,
        },
        "instruction": (
            "Write an operator-facing explanation of this RHF–HSM schedule using ONLY the provided data. "
            "Do not invent values. Keep it concise (≈150–250 words). "
            "Include: (1) feasibility status & main violations, (2) delivery risk (tardiness/deadlines), "
            "(3) key sequence issues (width monotonicity, largest width jumps, grade changes), "
            "(4) a short 'what to check next' section. "
            "Return plain text (no JSON)."
        ),
    }

    # Model settings (support both scenario JSON fields and env vars)
    model = str(getattr(scenario.llm, "model", "") or os.getenv("LLM_MODEL", "") or "deepseek-chat")
    temp = float(getattr(scenario.llm, "explain_temperature", None) or getattr(scenario.llm, "temperature", 0.2) or 0.2)
    max_tokens = int(getattr(scenario.llm, "explain_max_tokens", None) or getattr(scenario.llm, "max_tokens", 900) or 900)

    if log_fn:
        log_fn("llm_explain_request", {"model": model, "n_slabs": n, "kpis": kpis_small})

    try:
        raw = _call_llm_json(
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a production scheduling assistant for a reheating furnace + hot strip mill. "
                        "Be concrete, concise, and operational. Do not fabricate numbers."
                    ),
                },
                {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
            ],
            model=model,
            temperature=temp,
            max_tokens=max_tokens,
        )
    except Exception as e:
        if log_fn:
            log_fn("llm_explain_error", {"error": str(e)})
        return fallback

    # Clean possible code fences
    text = (raw or "").strip()
    text = re.sub(r"^```(?:text|md|markdown)?\s*", "", text, flags=re.IGNORECASE).strip()
    text = re.sub(r"\s*```$", "", text).strip()

    if not text:
        return fallback

    if log_fn:
        log_fn("llm_explain_ok", {"chars": len(text)})

    return text

