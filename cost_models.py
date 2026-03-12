from __future__ import annotations

from typing import Dict, List, Tuple

from data_models import Slab, ProcessParams, Scenario


WARMUP_GRADES = {"MRTRG00101", "Q235B"}
SOFT_GRADES = WARMUP_GRADES  # backward compat

HARD_INFEASIBLE_COST = 1e12
WARMUP_LENGTH = 20

GRADE_CHANGE_PENALTY = 100.0
LATE_WARMUP_GRADE_PENALTY = 250_000.0
WARMUP_GRADE_AFTER_NONWARMUP_PENALTY = 50_000.0

WIDTH_MONO_VIOLATION_PENALTY = 100_000.0


def width_step_penalty(delta_w: float) -> float:
    jump = abs(delta_w)
    if jump <= 30.0:
        return 0.0
    elif jump <= 70.0:
        return 20.0
    elif jump <= 120.0:
        return 60.0
    elif jump <= 180.0:
        return 150.0
    else:
        return 400.0


THICK_THRESHOLDS = [0.2, 0.5, 1.0]
THICK_PENALTIES = [0.0, 10.0, 40.0, 80.0]


def thickness_step_penalty(delta_t: float) -> float:
    jump = abs(delta_t)
    for thr, pen in zip(THICK_THRESHOLDS, THICK_PENALTIES):
        if jump <= thr:
            return pen
    return THICK_PENALTIES[-1]


TEMP_THRESHOLDS = [30.0, 60.0]
TEMP_PENALTIES = [5.0, 30.0]
TEMP_HARD_VIOLATION = 100_000.0


def temperature_step_penalty(delta_T: float) -> float:
    jump = abs(delta_T)
    if jump > TEMP_THRESHOLDS[1]:
        return TEMP_HARD_VIOLATION
    if jump <= TEMP_THRESHOLDS[0]:
        return TEMP_PENALTIES[0]
    return TEMP_PENALTIES[1]


BASE_DWELL_TIME = 30.0
DWELL_ALPHA_LENGTH = 0.01

CAPACITY_PENALTY_PER_SLAB = 10_000.0
DWELL_VIOLATION_SCALE = 500.0

DEFAULT_ENTRY_INTERVAL = 1.0

MM_TO_M = 1.0 / 1000.0
MM_TO_CM = 1.0 / 10.0


def _schedule_cost_detailed(sequence: List[Slab]) -> Tuple[float, Dict[str, float]]:
    if not sequence:
        return 0.0, {}

    warmup_grade_penalty = 0.0
    warmup_grade_late_violations = 0
    warmup_grade_after_nonwarmup_violations = 0

    thickness_penalty = 0.0
    width_step_penalty_sum = 0.0

    # Monotonicity split
    warmup_width_mono_penalty = 0.0
    post_width_mono_penalty = 0.0
    warmup_width_mono_violations = 0
    post_width_mono_violations = 0

    grade_change_penalty_sum = 0.0
    temperature_penalty_sum = 0.0

    seen_nonwarmup_in_warmup = False
    for pos, slab in enumerate(sequence):
        if slab.grade in WARMUP_GRADES:
            if pos >= WARMUP_LENGTH:
                warmup_grade_penalty += LATE_WARMUP_GRADE_PENALTY
                warmup_grade_late_violations += 1
            if pos < WARMUP_LENGTH and seen_nonwarmup_in_warmup:
                warmup_grade_penalty += WARMUP_GRADE_AFTER_NONWARMUP_PENALTY
                warmup_grade_after_nonwarmup_violations += 1
        else:
            if pos < WARMUP_LENGTH:
                seen_nonwarmup_in_warmup = True

    for i in range(len(sequence) - 1):
        s1 = sequence[i]
        s2 = sequence[i + 1]

        thickness_penalty += thickness_step_penalty(s2.thickness - s1.thickness)
        width_step_penalty_sum += width_step_penalty(s2.width - s1.width)

        # Warm-up: width non-decreasing (HARD)
        # Post: width non-increasing (soft but penalized)
        if i + 1 < WARMUP_LENGTH:
            if s2.width < s1.width:
                warmup_width_mono_penalty += WIDTH_MONO_VIOLATION_PENALTY
                warmup_width_mono_violations += 1
        else:
            if s2.width > s1.width:
                post_width_mono_penalty += WIDTH_MONO_VIOLATION_PENALTY
                post_width_mono_violations += 1

        if s1.grade != s2.grade:
            grade_change_penalty_sum += GRADE_CHANGE_PENALTY

        temperature_penalty_sum += temperature_step_penalty(s2.temperature - s1.temperature)

    hsm_cost = (
        warmup_grade_penalty
        + thickness_penalty
        + width_step_penalty_sum
        + warmup_width_mono_penalty
        + post_width_mono_penalty
        + grade_change_penalty_sum
        + temperature_penalty_sum
    )

    kpis: Dict[str, float] = {
        "warmup_grade_penalty": warmup_grade_penalty,
        "warmup_grade_late_violations": float(warmup_grade_late_violations),
        "warmup_grade_after_nonwarmup_violations": float(warmup_grade_after_nonwarmup_violations),

        # backward keys
        "warmup_soft_penalty": warmup_grade_penalty,
        "warmup_soft_late_violations": float(warmup_grade_late_violations),
        "warmup_soft_after_hard_violations": float(warmup_grade_after_nonwarmup_violations),

        "thickness_penalty": thickness_penalty,
        "width_step_penalty": width_step_penalty_sum,

        "warmup_width_mono_penalty": warmup_width_mono_penalty,
        "warmup_width_mono_violations": float(warmup_width_mono_violations),
        "post_warmup_width_mono_penalty": post_width_mono_penalty,
        "post_warmup_width_mono_violations": float(post_width_mono_violations),

        "width_mono_penalty": warmup_width_mono_penalty + post_width_mono_penalty,
        "width_mono_violations": float(warmup_width_mono_violations + post_width_mono_violations),

        "grade_change_penalty": grade_change_penalty_sum,
        "temperature_penalty": temperature_penalty_sum,
    }

    return hsm_cost, kpis


def _compute_hsm_completion_times(sequence: List[Slab], params: ProcessParams) -> List[float]:
    base = params.hsm.base_rolling_time
    coeff_len = params.hsm.time_coeff_length
    coeff_th = params.hsm.time_coeff_thickness

    processing_times: List[float] = []
    for slab in sequence:
        length_m = float(slab.length) * MM_TO_M
        thick_cm = float(slab.thickness) * MM_TO_CM
        t = base + coeff_len * length_m + coeff_th * thick_cm
        processing_times.append(t)

    completion_times: List[float] = []
    current = 0.0
    for t in processing_times:
        current += t
        completion_times.append(current)

    return completion_times


def _deadline_cost_detailed(sequence: List[Slab], params: ProcessParams) -> Tuple[float, Dict[str, float]]:
    if not sequence:
        return 0.0, {}

    completion_times = _compute_hsm_completion_times(sequence, params)

    deadline_violations = 0
    total_tardiness = 0.0
    weighted_tardiness = 0.0

    for slab, comp_time in zip(sequence, completion_times):
        if slab.deadline is None:
            continue

        tardiness = max(comp_time - float(slab.deadline), 0.0)
        if tardiness > 0.0:
            deadline_violations += 1
            total_tardiness += tardiness
            priority = float(slab.priority_level) if slab.priority_level is not None else 1.0
            weighted_tardiness += priority * tardiness

    kpis: Dict[str, float] = {
        "deadline_violations": float(deadline_violations),
        "total_tardiness": total_tardiness,
        "weighted_tardiness": weighted_tardiness,
        "deadline_penalty_raw": weighted_tardiness,
    }

    return weighted_tardiness, kpis


def _furnace_cost_detailed(sequence: List[Slab], params: ProcessParams) -> Tuple[Dict[str, float], Dict[str, float]]:
    if not sequence:
        return (
            {"energy_term": 0.0, "dwell_penalty_raw": 0.0, "capacity_penalty_raw": 0.0},
            {},
        )

    f_params = params.furnace
    entry_interval = float(getattr(f_params, "entry_interval", DEFAULT_ENTRY_INTERVAL))
    if entry_interval <= 0:
        entry_interval = max(params.hsm.base_rolling_time, 1.0)

    dwell_times: List[float] = []
    entry_times: List[float] = []
    exit_times: List[float] = []

    current_entry = 0.0
    for slab in sequence:
        dwell = BASE_DWELL_TIME + DWELL_ALPHA_LENGTH * float(slab.length)
        dwell_times.append(dwell)
        entry_times.append(current_entry)
        exit_times.append(current_entry + dwell)
        current_entry += entry_interval

    energy_term = sum(dwell_times)

    dwell_violation_penalty = 0.0
    dwell_violations = 0
    for dwell in dwell_times:
        if dwell < f_params.min_dwell_time:
            dwell_violations += 1
            dwell_violation_penalty += (f_params.min_dwell_time - dwell) * DWELL_VIOLATION_SCALE
        elif dwell > f_params.max_dwell_time:
            dwell_violations += 1
            dwell_violation_penalty += (dwell - f_params.max_dwell_time) * DWELL_VIOLATION_SCALE

    capacity_overload_penalty = 0.0
    capacity_overloads = 0
    max_cap = f_params.max_capacity

    for t in entry_times:
        occ = 0
        for e, x in zip(entry_times, exit_times):
            if e <= t < x:
                occ += 1
        if occ > max_cap:
            overflow = occ - max_cap
            capacity_overloads += overflow
            capacity_overload_penalty += overflow * CAPACITY_PENALTY_PER_SLAB

    raw_terms = {
        "energy_term": energy_term,
        "dwell_penalty_raw": dwell_violation_penalty,
        "capacity_penalty_raw": capacity_overload_penalty,
    }

    kpis: Dict[str, float] = {
        "furnace_energy_term": energy_term,
        "furnace_dwell_violation_penalty": dwell_violation_penalty,
        "furnace_dwell_violations": float(dwell_violations),
        "furnace_capacity_overload_penalty": capacity_overload_penalty,
        "furnace_capacity_overloads": float(capacity_overloads),
        "furnace_entry_interval": float(entry_interval),
    }

    return raw_terms, kpis


def evaluate_sequence(sequence: List[Slab], params: ProcessParams, scenario: Scenario) -> Tuple[float, Dict[str, float]]:
    if not sequence:
        return 0.0, {}

    hsm_cost_raw, hsm_kpis = _schedule_cost_detailed(sequence)

    furnace_raw_terms, furnace_kpis = _furnace_cost_detailed(sequence, params)
    energy_term = furnace_raw_terms["energy_term"]
    dwell_penalty_raw = furnace_raw_terms["dwell_penalty_raw"] + furnace_raw_terms["capacity_penalty_raw"]

    deadline_penalty_raw, deadline_kpis = _deadline_cost_detailed(sequence, params)

    w = scenario.weights
    total_cost = (
        w.transition_penalties * hsm_cost_raw
        + w.energy * energy_term
        + w.dwell_time_penalties * dwell_penalty_raw
        + w.deadline_penalties * deadline_penalty_raw
    )

    kpis: Dict[str, float] = {}
    kpis.update(hsm_kpis)
    kpis.update(furnace_kpis)
    kpis.update(deadline_kpis)

    warmup_late = kpis.get("warmup_soft_late_violations", 0.0)
    warmup_after_hard = kpis.get("warmup_soft_after_hard_violations", 0.0)
    warmup_width_mono_viol = kpis.get("warmup_width_mono_violations", 0.0)

    hard_infeasible = (warmup_late > 0.0) or (warmup_after_hard > 0.0) or (warmup_width_mono_viol > 0.0)

    if hard_infeasible:
        total_cost = HARD_INFEASIBLE_COST

    kpis["hard_infeasible"] = 1.0 if hard_infeasible else 0.0
    kpis["hsm_cost_raw"] = hsm_cost_raw
    kpis["energy_term_raw"] = energy_term
    kpis["furnace_dwell_penalty_raw"] = dwell_penalty_raw
    kpis["deadline_penalty_raw"] = deadline_penalty_raw
    kpis["total_cost"] = total_cost

    return total_cost, kpis
