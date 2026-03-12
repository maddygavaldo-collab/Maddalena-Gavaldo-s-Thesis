from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from types import SimpleNamespace

import pandas as pd

from data_models import ProcessParams, Scenario, Slab
from data_models import FurnaceParams, HSMParams, LLMConfig, Weights


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(s).strip().lower())


def _pick_column(df: pd.DataFrame, aliases: List[str]) -> Optional[str]:
    norm_cols = {_norm(c): c for c in df.columns}
    wanted = [_norm(a) for a in aliases]

    for a in wanted:
        if a in norm_cols:
            return norm_cols[a]

    for a in wanted:
        for nc, orig in norm_cols.items():
            if a and a in nc:
                return orig

    return None


def _excel_serial_to_datetime(x: float) -> datetime:
    return pd.to_datetime(x, unit="D", origin="1899-12-30").to_pydatetime()


def _coerce_deadline_column(col: pd.Series) -> Tuple[pd.Series, pd.Series, str]:
    dt = pd.to_datetime(col, errors="coerce")
    have_dt = dt.notna()

    deadline_dt = dt.where(have_dt, pd.NaT)

    num = pd.to_numeric(col, errors="coerce")

    excel_like = num.notna() & (num >= 20000) & (~have_dt)
    if excel_like.any():
        dt2 = num[excel_like].apply(_excel_serial_to_datetime)
        deadline_dt.loc[excel_like] = pd.to_datetime(dt2)
        have_dt = deadline_dt.notna()

    note = "datetime -> minutes from earliest; numeric kept as-is; excel serial supported"

    deadline_numeric = num.copy()
    if have_dt.any():
        earliest = deadline_dt.min()
        mins = (deadline_dt - earliest).dt.total_seconds() / 60.0
        deadline_numeric = deadline_numeric.where(~have_dt, mins)

    return deadline_numeric, deadline_dt, note


def _get(d: Dict[str, Any], key: str, default: Any) -> Any:
    v = d.get(key, default)
    return default if v is None else v


def load_process_params(path: str | Path) -> ProcessParams:
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)

    furnace_raw = raw.get("furnace", {}) or {}
    hsm_raw = raw.get("hsm", {}) or {}

    furnace = FurnaceParams(
        max_capacity=int(_get(furnace_raw, "max_capacity", 20)),
        min_dwell_time=float(_get(furnace_raw, "min_dwell_time", 20.0)),
        max_dwell_time=float(_get(furnace_raw, "max_dwell_time", 120.0)),
        target_delta_T=float(_get(furnace_raw, "target_delta_T", 0.0)),
        entry_interval=float(_get(furnace_raw, "entry_interval", 0.0)),
    )

    hsm = HSMParams(
        base_rolling_time=float(_get(hsm_raw, "base_rolling_time", 1.0)),
        time_coeff_length=float(_get(hsm_raw, "time_coeff_length", 0.0)),
        time_coeff_thickness=float(_get(hsm_raw, "time_coeff_thickness", 0.0)),
        length_unit=str(_get(hsm_raw, "length_unit", "m")),
        thickness_unit=str(_get(hsm_raw, "thickness_unit", "cm")),
    )

    return ProcessParams(furnace=furnace, hsm=hsm)


def load_scenario(path: str | Path) -> Scenario:
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)

    weights_raw = raw.get("weights", {}) or {}
    llm_raw = raw.get("llm", {}) or {}

    weights = Weights(
        energy=float(_get(weights_raw, "energy", 1.0)),
        transition_penalties=float(_get(weights_raw, "transition_penalties", 1.0)),
        dwell_time_penalties=float(_get(weights_raw, "dwell_time_penalties", 1.0)),
        deadline_penalties=float(_get(weights_raw, "deadline_penalties", 0.0)),
    )

    llm = LLMConfig(
        use_llm_init=bool(_get(llm_raw, "use_llm_init", True)),
        use_llm_repair=bool(_get(llm_raw, "use_llm_repair", False)),
        use_llm_diversification=bool(_get(llm_raw, "use_llm_diversification", False)),
        init_n=int(_get(llm_raw, "init_n", 0)),
        repair_every=int(_get(llm_raw, "repair_every", 20)),
        repair_rate=float(_get(llm_raw, "repair_rate", 0.2)),
        repair_random_frac=float(_get(llm_raw, "repair_random_frac", 0.2)),
        max_repairs_per_gen=int(_get(llm_raw, "max_repairs_per_gen", 2)),
        max_repairs_total=int(_get(llm_raw, "max_repairs_total", 200)),
        repair_only_if_infeasible=bool(_get(llm_raw, "repair_only_if_infeasible", False)),
        prompt_compact=bool(_get(llm_raw, "prompt_compact", True)),
        repair_trigger_weighted_tardiness=float(_get(llm_raw, "repair_trigger_weighted_tardiness", 0.0)),
        repair_trigger_deadline_violations=float(_get(llm_raw, "repair_trigger_deadline_violations", 0.0)),
        repair_trigger_width_mono_violations=float(_get(llm_raw, "repair_trigger_width_mono_violations", 0.0)),
        repair_trigger_post_width_mono_violations=float(_get(llm_raw, "repair_trigger_post_width_mono_violations", 0.0)),
        repair_max_moves_per_call=int(_get(llm_raw, "repair_max_moves_per_call", 2)),
        repair_candidate_moves_cap=int(_get(llm_raw, "repair_candidate_moves_cap", 20)),
        repair_fallback_greedy=bool(_get(llm_raw, "repair_fallback_greedy", True)),
        accept_cost_tol_abs=float(_get(llm_raw, "accept_cost_tol_abs", 0.0)),
        accept_cost_tol_rel=float(_get(llm_raw, "accept_cost_tol_rel", 0.0)),
        accept_metric_tol_abs=float(_get(llm_raw, "accept_metric_tol_abs", 0.0)),
        diversify_guided=bool(_get(llm_raw, "diversify_guided", True)),
        diversify_candidate_moves_cap=int(_get(llm_raw, "diversify_candidate_moves_cap", 60)),
        diversify_max_moves_per_plan=int(_get(llm_raw, "diversify_max_moves_per_plan", 6)),
        diversify_min_unique_plans=int(_get(llm_raw, "diversify_min_unique_plans", 2)),
        diversify_protect_gens=int(_get(llm_raw, "diversify_protect_gens", 3)),
        diversify_similarity_max=float(_get(llm_raw, "diversify_similarity_max", 0.985))
    )

    scenario = Scenario(
        name=str(_get(raw, "name", "scenario")),
        seed=int(_get(raw, "seed", 0)),
        description=raw.get("description", None),
        weights=weights,
        llm=llm,
        goals=list(raw.get("goals", []) or []),
        extra={k: v for k, v in raw.items() if k not in ("name", "seed", "description", "weights", "llm", "goals", "ga")},
    )

    if "ga" in raw:
        ga_raw = raw["ga"] or {}
        scenario.ga = SimpleNamespace(**ga_raw) if isinstance(ga_raw, dict) else ga_raw

    return scenario



def load_slabs_from_excel(
    slab_excel_path: str | Path,
    sheet_name: str = "Sheet1",
    n_rows: Optional[int] = None,
) -> Tuple[List[Slab], Dict[str, Any]]:
    df = pd.read_excel(slab_excel_path, sheet_name=sheet_name)

    if n_rows is not None:
        df = df.head(int(n_rows))

    columns_used: Dict[str, str] = {}

    col_slab = _pick_column(df, ["Slab ID", "slab_id", "slabid", "id slab", "slab"])
    col_grade = _pick_column(df, ["Grade", "steel grade", "material", "quality"])
    col_len = _pick_column(df, ["Slab Length", "length", "slab_len"])
    col_thk = _pick_column(df, ["Slab Thickness", "thickness", "slab_thk"])
    col_w = _pick_column(df, ["Slab Width", "width", "slab_w"])
    col_temp = _pick_column(df, ["Slab T In", "temperature", "temp", "t in", "slab_temp"])

    required = {
        "slab_id": col_slab,
        "grade": col_grade,
        "length": col_len,
        "thickness": col_thk,
        "width": col_w,
        "temperature": col_temp,
    }
    missing = [k for k, v in required.items() if v is None]
    if missing:
        raise ValueError(f"Missing required columns in Excel: {missing}. Columns found: {list(df.columns)}")

    for k, v in required.items():
        columns_used[k] = str(v)

    col_order = _pick_column(df, ["Order ID", "order_id", "order"])
    col_client = _pick_column(df, ["Client ID", "client_id", "client"])
    col_deadline = _pick_column(df, ["Deadline", "due date", "due", "ddl"])
    col_prio = _pick_column(df, ["Priority Level (1-4)", "priority", "prio", "priority_level"])

    if col_order:
        columns_used["order_id"] = col_order
    if col_client:
        columns_used["client_id"] = col_client
    if col_deadline:
        columns_used["deadline"] = col_deadline
    if col_prio:
        columns_used["priority_level"] = col_prio

    deadline_note = ""
    deadline_numeric = None
    deadline_dt = None
    if col_deadline:
        deadline_numeric, deadline_dt, deadline_note = _coerce_deadline_column(df[col_deadline])

    df = df.reset_index(drop=True)

    slabs: List[Slab] = []
    for i, row in df.iterrows():
        slab = Slab(
            index=int(i),
            slab_id=str(row[col_slab]),
            grade=str(row[col_grade]),
            length=float(row[col_len]),
            thickness=float(row[col_thk]),
            width=float(row[col_w]),
            temperature=float(row[col_temp]),
        )

        if col_order:
            slab.order_id = None if pd.isna(row[col_order]) else str(row[col_order])
        if col_client:
            slab.client_id = None if pd.isna(row[col_client]) else str(row[col_client])
        if col_prio:
            try:
                slab.priority_level = int(row[col_prio])
            except Exception:
                slab.priority_level = None

        if col_deadline and deadline_numeric is not None and deadline_dt is not None:
            dl_num = deadline_numeric.iloc[i]
            slab.deadline = None if pd.isna(dl_num) else float(dl_num)

            dl_dt = deadline_dt.iloc[i]
            slab.deadline_dt = None if pd.isna(dl_dt) else pd.to_datetime(dl_dt).to_pydatetime()

        slabs.append(slab)

    calib = {
        "sheet_name": sheet_name,
        "n_rows": int(len(df)),
        "columns_used": columns_used,
        "note": "Robust header matching (normalized). Internal index forced to 0..n-1 (GA-safe). "
                "Deadlines: datetime -> minutes from earliest; numeric kept; Excel serial supported. "
                "Original calendar deadlines preserved in Slab.deadline_dt (for export).",
        "deadline_normalization": deadline_note or None,
    }
    return slabs, calib


def load_all_inputs(
    slab_excel_path: str | Path,
    process_params_json_path: str | Path,
    scenario_json_path: str | Path,
    sheet_name: str = "Sheet1",
    n_rows: Optional[int] = None,
) -> Tuple[List[Slab], ProcessParams, Scenario, Dict[str, Any]]:
    process_params = load_process_params(process_params_json_path)
    scenario = load_scenario(scenario_json_path)
    slabs, calib = load_slabs_from_excel(slab_excel_path, sheet_name=sheet_name, n_rows=n_rows)
    return slabs, process_params, scenario, calib
