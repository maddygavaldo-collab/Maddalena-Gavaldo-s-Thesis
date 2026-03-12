from __future__ import annotations

import argparse
import json
import os
import re
import time
from typing import Any, Dict, List, Optional, Tuple

import requests

from cost_models import evaluate_sequence, WARMUP_GRADES, WARMUP_LENGTH
from data_io import load_all_inputs
from data_models import ProcessParams, Scenario, Slab
from ga_core import repair_hard_constraints
from persistence import (
    export_schedule_to_mes_stub,
    generate_run_id,
    log_llm_event,
    save_kpis_json,
    save_llm_text,
    save_run_metadata,
    save_schedule_excel,
)


# ----------------------------
# DeepSeek API helpers
# ----------------------------
def _deepseek_base_url() -> str:
    return os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com").rstrip("/")


def deepseek_chat_completion(
    messages: List[Dict[str, str]],
    model: str,
    temperature: float = 0.0,
    max_tokens: int = 2000,
    timeout_s: int = 180,
) -> str:
    api_key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("Missing DEEPSEEK_API_KEY env var.")

    url = _deepseek_base_url() + "/chat/completions"
    payload = {
        "model": model,
        "messages": messages,
        "temperature": float(temperature),
        "max_tokens": int(max_tokens),
    }
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    r = requests.post(url, headers=headers, json=payload, timeout=timeout_s)
    r.raise_for_status()
    data = r.json()

    try:
        return data["choices"][0]["message"]["content"]
    except Exception as e:
        raise RuntimeError(f"Unexpected DeepSeek response format: {data}") from e


# ----------------------------
# Utilities
# ----------------------------
def _extract_json_block(text: str) -> Optional[str]:
    if not text:
        return None

    fence = re.search(r"```json\s*(.*?)\s*```", text, flags=re.DOTALL | re.IGNORECASE)
    if fence:
        return fence.group(1).strip()

    obj = re.search(r"(\{.*\})", text, flags=re.DOTALL)
    if obj:
        return obj.group(1).strip()

    arr = re.search(r"(\[.*\])", text, flags=re.DOTALL)
    if arr:
        return arr.group(1).strip()

    return None


def _safe_json_loads(s: str) -> Optional[Any]:
    try:
        return json.loads(s)
    except Exception:
        return None


def _to_jsonable(x: Any) -> Any:
    try:
        json.dumps(x)
        return x
    except Exception:
        return str(x)


def _sanitize_perm(perm: List[Any], n: int) -> List[int]:
    out: List[int] = []
    seen = set()
    for v in perm:
        if isinstance(v, bool):
            continue
        if isinstance(v, (int, float)) and int(v) == v:
            iv = int(v)
            if 0 <= iv < n and iv not in seen:
                out.append(iv)
                seen.add(iv)

    for i in range(n):
        if i not in seen:
            out.append(i)
    return out


def _enforce_warmup_block(perm: List[int], slabs: List[Slab]) -> List[int]:
    warmup_ids = [i for i in perm if slabs[i].grade in set(WARMUP_GRADES)]
    non_warmup_ids = [i for i in perm if slabs[i].grade not in set(WARMUP_GRADES)]

    warmup_block = warmup_ids[:WARMUP_LENGTH]
    remaining_warmup = warmup_ids[WARMUP_LENGTH:]

    new_perm = warmup_block + non_warmup_ids + remaining_warmup
    return _sanitize_perm(new_perm, len(slabs))


def _baseline_perm(slabs: List[Slab]) -> List[int]:
    warmup = [i for i, s in enumerate(slabs) if s.grade in set(WARMUP_GRADES)]
    rest = [i for i, s in enumerate(slabs) if s.grade not in set(WARMUP_GRADES)]

    rest_sorted = sorted(
        rest,
        key=lambda i: (slabs[i].width, slabs[i].thickness, slabs[i].slab_id),
        reverse=True,
    )

    perm = warmup[:WARMUP_LENGTH] + rest_sorted + warmup[WARMUP_LENGTH:]
    return _sanitize_perm(perm, len(slabs))


def evaluate_perm(
    perm: List[int],
    slabs: List[Slab],
    process_params: ProcessParams,
    scenario: Scenario,
) -> Tuple[float, Dict[str, Any]]:
    sequence = [slabs[i] for i in perm]
    cost, kpis = evaluate_sequence(sequence, process_params, scenario)
    return float(cost), kpis


def _build_prompt(
    slabs: List[Slab],
    process_params: ProcessParams,
    scenario: Scenario,
    baseline_perm: List[int],
    candidates_per_call: int,
    calib: Optional[Dict[str, Any]] = None,
) -> Tuple[List[Dict[str, str]], Dict[str, Any]]:
    sys = (
        "You are an optimisation assistant. "
        "Given a set of slabs and constraints, return candidate permutations of indices (0-based). "
        "Your goal is to minimise a weighted objective while respecting hard constraints. "
        "Return ONLY JSON.\n\n"
        "Output format:\n"
        "{\n"
        '  "perms": [ [..], [..], ... ]\n'
        "}\n"
        "Each perm should be a list of 0-based indices covering all slabs exactly once.\n"
    )

    slab_rows = []
    for i, s in enumerate(slabs):
        slab_rows.append(
            {
                "i": i,
                "slab_id": s.slab_id,
                "grade": s.grade,
                "width": s.width,
                "thickness": s.thickness,
                "length": s.length,
                "t_in": s.temperature,  # <-- in your data_io it's "temperature"
                "order_id": getattr(s, "order_id", None),
                "client_id": getattr(s, "client_id", None),
                "deadline": getattr(s, "deadline", None),
                "priority": getattr(s, "priority_level", None),
            }
        )

    constraints = {
        "warmup": {
            "length": int(WARMUP_LENGTH),
            "grades": list(WARMUP_GRADES),
            "meaning": "First positions must be warm-up grade block; avoid contamination after warm-up.",
        },
        "width_monotonicity": "Warm-up non-decreasing; after warm-up non-increasing (soft penalty allowed post warm-up).",
        "hard_feasibility": "Must be hard-feasible for furnace constraints; a hard-repair will be applied anyway.",
    }

    payload = {
        "slabs": slab_rows,
        "process_params": process_params.to_dict() if hasattr(process_params, "to_dict") else str(process_params),
        "scenario": scenario.to_dict() if hasattr(scenario, "to_dict") else str(scenario),
        "constraints": constraints,
        "baseline_hint": {"perm": baseline_perm},
        "candidates_per_call": int(candidates_per_call),
        "calibration": calib or {},
    }

    user = (
        f"Produce {candidates_per_call} candidate permutations. "
        "Use the baseline_hint as a starting point but feel free to improve it.\n\n"
        "Return ONLY JSON as specified.\n\n"
        "DATA:\n"
        + json.dumps(payload, ensure_ascii=False)
    )

    messages = [
        {"role": "system", "content": sys},
        {"role": "user", "content": user},
    ]
    return messages, payload


# ----------------------------
# Main
# ----------------------------
def main() -> int:
    ap = argparse.ArgumentParser(description="LLM-only (DeepSeek) solver for RHF-HSM sequencing (no GA).")

    ap.add_argument("--slabs", default="data/slabs.xlsx")
    ap.add_argument("--process", default="data/process_params.json")
    ap.add_argument("--scenario", default="data/scenario.json")
    ap.add_argument("--sheet", default="Sheet1")
    ap.add_argument("--n_rows", type=int, default=0, help="0 = all rows")

    ap.add_argument("--model", default="deepseek-chat")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--max_tokens", type=int, default=2000)
    ap.add_argument("--timeout_s", type=int, default=180)
    ap.add_argument("--attempts", type=int, default=3)
    ap.add_argument("--candidates_per_call", type=int, default=1)

    ap.add_argument("--seed", type=int, default=0)

    args = ap.parse_args()

    n_rows = None if args.n_rows == 0 else int(args.n_rows)

    # ✅ Correct call + correct unpack (4 returns)
    slabs, process_params, scenario, calib = load_all_inputs(
        slab_excel_path=args.slabs,
        process_params_json_path=args.process,
        scenario_json_path=args.scenario,
        sheet_name=args.sheet,
        n_rows=n_rows,
    )

    print(f"Loaded {len(slabs)} slabs from Excel.")
    print(f"Scenario: {scenario.name}")
    print(f"Description: {scenario.description}")
    print(f"Calibration: columns_used={calib.get('columns_used', {})}")

    if len(slabs) == 0:
        raise RuntimeError("0 slabs loaded. Check Excel path/sheet name.")

    run_id = generate_run_id()
    print(f"Run ID: {run_id}")

    # --- runtime tracking ---
    t_run0 = time.perf_counter()
    llm_time_total = 0.0
    postprocess_time_total = 0.0
    n_candidates_evaluated = 0

    baseline = _baseline_perm(slabs)
    save_llm_text(run_id, "llm_only_baseline_perm.json", json.dumps({"perm": baseline}, indent=2), base_dir="runs")

    best_cost = float("inf")
    best_perm: Optional[List[int]] = None
    best_kpis: Optional[Dict[str, Any]] = None
    best_src: Dict[str, Any] = {"source": "none"}

    for attempt in range(args.attempts):
        messages, payload = _build_prompt(
            slabs,
            process_params,
            scenario,
            baseline_perm=baseline,
            candidates_per_call=args.candidates_per_call,
            calib=calib,
        )

        save_llm_text(run_id, f"llm_only_prompt_attempt_{attempt}.json", json.dumps(messages, indent=2), base_dir="runs")
        save_llm_text(run_id, f"llm_only_payload_attempt_{attempt}.json", json.dumps(payload, indent=2), base_dir="runs")

        log_llm_event(
            run_id,
            "llm_only_request",
            {
                "attempt": attempt,
                "model": args.model,
                "temperature": args.temperature,
                "max_tokens": args.max_tokens,
                "timeout_s": args.timeout_s,
                "candidates_per_call": args.candidates_per_call,
            },
            base_dir="runs",
        )

        t0 = time.perf_counter()
        content = deepseek_chat_completion(
            messages,
            model=args.model,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            timeout_s=args.timeout_s,
        )
        dt = time.perf_counter() - t0
        llm_time_total += float(dt)

        save_llm_text(run_id, f"llm_only_raw_response_attempt_{attempt}.txt", content, base_dir="runs")
        log_llm_event(
            run_id,
            "llm_only_response",
            {"attempt": attempt, "elapsed_s": float(dt), "chars": int(len(content))},
            base_dir="runs",
        )

        js = _extract_json_block(content)
        obj = _safe_json_loads(js) if js is not None else None
        if obj is None:
            obj = _safe_json_loads(content)

        if obj is None:
            log_llm_event(run_id, "llm_only_parse_failed", {"attempt": attempt}, base_dir="runs")
            continue

        perms_raw: List[Any]
        if isinstance(obj, dict) and "perms" in obj and isinstance(obj["perms"], list):
            perms_raw = obj["perms"]
        elif isinstance(obj, dict) and "perm" in obj and isinstance(obj["perm"], list):
            perms_raw = [obj["perm"]]
        else:
            perms_raw = []

        save_llm_text(
            run_id,
            f"llm_only_parsed_json_attempt_{attempt}.json",
            json.dumps(_to_jsonable(obj), indent=2, ensure_ascii=False),
            base_dir="runs",
        )

        for ci, perm_any in enumerate(perms_raw):
            if not isinstance(perm_any, list):
                continue

            t_pp0 = time.perf_counter()

            perm = _sanitize_perm(perm_any, len(slabs))
            perm = _enforce_warmup_block(perm, slabs)
            perm = repair_hard_constraints(perm, slabs)

            cost, kpis = evaluate_perm(perm, slabs, process_params, scenario)

            postprocess_time_total += (time.perf_counter() - t_pp0)
            n_candidates_evaluated += 1

            if cost < best_cost:
                best_cost, best_perm, best_kpis = cost, perm, kpis
                best_src = {"source": "llm", "attempt": attempt, "candidate_idx": ci}

    if best_perm is None or best_kpis is None:
        raise RuntimeError("LLM-only failed to produce any valid candidate permutations.")

    total_elapsed = time.perf_counter() - t_run0

    # Add runtime fields (aligned to GA conventions)
    best_kpis["elapsed_seconds"] = float(total_elapsed)
    best_kpis["llm_time_seconds_total"] = float(llm_time_total)
    best_kpis["postprocess_seconds_total"] = float(postprocess_time_total)
    best_kpis["candidates_evaluated"] = int(n_candidates_evaluated)
    best_kpis["llm_time_seconds_mean_per_call"] = float(llm_time_total / max(1, int(args.attempts)))
    best_kpis["postprocess_seconds_mean_per_candidate"] = float(postprocess_time_total / max(1, int(n_candidates_evaluated)))

    sequence = [slabs[i] for i in best_perm]
    save_schedule_excel(run_id, sequence, base_dir="runs")
    save_kpis_json(run_id, best_kpis, base_dir="runs")

    # history.csv (single-step) for comparability
    run_dir = os.path.join("runs", f"run_{run_id}")
    os.makedirs(run_dir, exist_ok=True)
    history_path = os.path.join(run_dir, "history.csv")
    with open(history_path, "w", encoding="utf-8") as f:
        f.write("generation,best_global,elapsed_seconds,repair_attempted,repair_accepted,div_attempted,div_injected\n")
        f.write(f"0,{best_cost:.6f},{best_kpis['elapsed_seconds']:.6f},0,0,0,0\n")

    export_schedule_to_mes_stub(run_id, sequence, base_dir="runs")

    meta = {
        "run_type": "llm_only_deepseek",
        "seed": int(args.seed),
        "timing": {
            "elapsed_seconds": float(best_kpis.get("elapsed_seconds", 0.0)),
            "llm_time_seconds_total": float(best_kpis.get("llm_time_seconds_total", 0.0)),
            "postprocess_seconds_total": float(best_kpis.get("postprocess_seconds_total", 0.0)),
            "candidates_evaluated": int(best_kpis.get("candidates_evaluated", 0)),
        },
        "inputs": {
            "slabs_excel": str(args.slabs),
            "sheet": str(args.sheet),
            "process_params_json": str(args.process),
            "scenario_json": str(args.scenario),
            "n_rows": int(args.n_rows),
            "calibration": calib,
        },
        "llm": {
            "model": str(args.model),
            "temperature": float(args.temperature),
            "max_tokens": int(args.max_tokens),
            "timeout_s": int(args.timeout_s),
            "attempts": int(args.attempts),
            "candidates_per_call": int(args.candidates_per_call),
        },
        "best_source": best_src,
        "best_cost": float(best_cost),
    }
    save_run_metadata(run_id, meta, base_dir="runs")

    print("\nSaved:")
    print(f"  schedule.xlsx           -> runs/run_{run_id}/schedule.xlsx")
    print(f"  kpis.json               -> runs/run_{run_id}/kpis.json")
    print(f"  history.csv             -> runs/run_{run_id}/history.csv")
    print(f"  schedule_for_mes.json   -> runs/run_{run_id}/schedule_for_mes.json")
    print(f"  llm logs                -> runs/run_{run_id}/llm_logs.jsonl")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
