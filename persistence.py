from __future__ import annotations

import csv
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List

import pandas as pd

from data_models import Slab, Scenario


def _ensure_dir(base_dir: str | Path) -> Path:
    base_path = Path(base_dir)
    base_path.mkdir(parents=True, exist_ok=True)
    return base_path


def get_run_dir(run_id: str, base_dir: str | Path = "runs") -> Path:
    base_path = _ensure_dir(base_dir)
    run_path = base_path / f"run_{run_id}"
    run_path.mkdir(parents=True, exist_ok=True)
    return run_path


def generate_run_id() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def save_run_summary(
    run_id: str,
    scenario: Scenario,
    best_cost: float,
    best_cost_history: List[float],
    base_dir: str | Path = "runs",
) -> Path:
    base_path = _ensure_dir(base_dir)
    csv_path = base_path / "runs.csv"

    timestamp = datetime.now().isoformat(timespec="seconds")
    n_generations = len(best_cost_history)

    header = ["run_id", "timestamp", "scenario_name", "scenario_description", "best_cost", "n_generations"]
    row = [run_id, timestamp, scenario.name, scenario.description or "", best_cost, n_generations]

    file_exists = csv_path.exists()
    with csv_path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(header)
        writer.writerow(row)

    return csv_path


def save_run_metadata(run_id: str, metadata: Dict[str, Any], base_dir: str | Path = "runs") -> Path:
    run_dir = get_run_dir(run_id, base_dir=base_dir)
    path = run_dir / "run_metadata.json"
    with path.open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)
    return path


def save_history_csv(
    run_id: str,
    history_rows: Iterable[Dict[str, Any]],
    base_dir: str | Path = "runs",
) -> Path:
    """
    Writes a complete, parseable CSV with stable columns.
    If rows are empty, writes an empty file (no crash).
    """
    run_dir = get_run_dir(run_id, base_dir=base_dir)
    path = run_dir / "history.csv"

    rows = list(history_rows)
    if not rows:
        path.write_text("", encoding="utf-8")
        return path

    df = pd.DataFrame(rows)

    # Optional: stable, friendly column ordering if present
    preferred = [
        "generation",
        "best_global",
        "pop_best",
        "pop_avg",
        "pop_std",
        "repair_attempted",
        "repair_accepted",
        "repair_skipped",
        "repair_budget_left",
        "div_attempted",
        "div_injected",
        "elapsed_seconds",
    ]
    cols = list(df.columns)
    ordered = [c for c in preferred if c in cols] + [c for c in cols if c not in preferred]
    df = df[ordered]

    df.to_csv(path, index=False)
    return path


def save_schedule_excel(run_id: str, sequence: List[Slab], base_dir: str | Path = "runs") -> Path:
    run_dir = get_run_dir(run_id, base_dir=base_dir)
    path = run_dir / "schedule.xlsx"

    def fmt_deadline_dt(slab: Slab) -> str | None:
        dt = getattr(slab, "deadline_dt", None)
        if dt is None or pd.isna(dt):
            return None
        return pd.to_datetime(dt).strftime("%d/%m/%Y")

    rows = [
        {
            "position": pos + 1,
            "index": slab.index,  # GA-safe index (0..n-1)
            "slab_id": slab.slab_id,
            "grade": slab.grade,
            "slab_thickness": slab.thickness,
            "slab_width": slab.width,
            "slab_temperature": slab.temperature,
            "slab_length": slab.length,
            "order_id": slab.order_id,
            "client_id": slab.client_id,
            "deadline_min": slab.deadline,  # numeric (minutes / horizon)
            "deadline_date": fmt_deadline_dt(slab),  # human-readable gg/mm/aaaa
            "priority_level": slab.priority_level,
        }
        for pos, slab in enumerate(sequence)
    ]

    pd.DataFrame(rows).to_excel(path, index=False)
    return path


def save_kpis_json(run_id: str, kpis: Dict[str, float], base_dir: str | Path = "runs") -> Path:
    run_dir = get_run_dir(run_id, base_dir=base_dir)
    path = run_dir / "kpis.json"
    with path.open("w", encoding="utf-8") as f:
        json.dump(kpis, f, indent=2, ensure_ascii=False)
    return path


def export_schedule_to_mes_stub(run_id: str, sequence: List[Slab], base_dir: str | Path = "runs") -> Path:
    run_dir = get_run_dir(run_id, base_dir=base_dir)
    path = run_dir / "schedule_for_mes.json"

    schedule_payload = [
        {
            "position": pos + 1,
            "slab_id": slab.slab_id,
            "grade": slab.grade,
            "width": slab.width,
            "thickness": slab.thickness,
            "length": slab.length,
            "order_id": slab.order_id,
            "client_id": slab.client_id,
        }
        for pos, slab in enumerate(sequence)
    ]

    payload = {
        "run_id": run_id,
        "exported_at": datetime.now().isoformat(timespec="seconds"),
        "schedule": schedule_payload,
    }

    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    return path


def _append_jsonl(path: Path, record: Dict[str, Any]) -> None:
    """
    Proper JSONL: one JSON object per line.
    Any internal newlines in strings are escaped as '\\n' by json.dumps.
    """
    if "timestamp" not in record:
        record = {"timestamp": datetime.now().isoformat(timespec="seconds"), **record}
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def log_llm_event(run_id: str, kind: str, payload: Dict[str, Any], base_dir: str | Path = "runs") -> Path:
    """
    Writes: {"timestamp": "...", "kind": "...", "payload": {...}}
    This is robust and easy to parse later.
    """
    run_dir = get_run_dir(run_id, base_dir=base_dir)
    path = run_dir / "llm_logs.jsonl"
    record = {"timestamp": datetime.now().isoformat(timespec="seconds"), "kind": kind, "payload": payload}
    _append_jsonl(path, record)
    return path


def log_operator_event(run_id: str, kind: str, payload: Dict[str, Any], base_dir: str | Path = "runs") -> Path:
    """
    Writes: {"timestamp": "...", "kind": "...", "payload": {...}}
    Same structure as LLM logs for consistency.
    """
    run_dir = get_run_dir(run_id, base_dir=base_dir)
    path = run_dir / "operator_logs.jsonl"
    record = {"timestamp": datetime.now().isoformat(timespec="seconds"), "kind": kind, "payload": payload}
    _append_jsonl(path, record)
    return path


def save_llm_text(run_id: str, kind: str, text: str, base_dir: str | Path = "runs") -> Path:
    # Keep backward-compatible behavior: saved into llm_logs.jsonl
    return log_llm_event(run_id, kind=kind, payload={"text": text}, base_dir=base_dir)
