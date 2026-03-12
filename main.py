from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import pandas as pd

from cost_models import evaluate_sequence
from data_io import load_all_inputs
from data_models import Slab, Scenario
from ga_core import run_ga
from genai_layer import (
    apply_operator_request_with_llm,
    explain_schedule_deterministic,
    explain_schedule_with_llm,
    llm_init_population,
    llm_repair_schedule,
    propose_new_schedules,
)
from persistence import (
    export_schedule_to_mes_stub,
    generate_run_id,
    get_run_dir,
    log_operator_event,
    save_history_csv,
    save_kpis_json,
    save_llm_text,
    save_run_metadata,
    save_run_summary,
    save_schedule_excel,
)


def export_schedule_to_excel_for_manual(run_id: str, slabs: List[Slab], perm: List[int], base_dir: str = "runs") -> Path:
    run_dir = get_run_dir(run_id, base_dir=base_dir)
    path = run_dir / "schedule_manual_edit.xlsx"

    rows = []
    for pos, idx in enumerate(perm, start=1):
        s = slabs[idx]
        rows.append(
            {
                "position": pos,
                "index": s.index,
                "slab_id": s.slab_id,
                "grade": s.grade,
                "slab_thickness": s.thickness,
                "slab_width": s.width,
                "slab_temperature": s.temperature,
                "slab_length": s.length,
                "order_id": getattr(s, "order_id", None),
                "client_id": getattr(s, "client_id", None),
                "deadline_min": getattr(s, "deadline", None),
                "priority_level": getattr(s, "priority_level", None),
            }
        )

    pd.DataFrame(rows).to_excel(path, index=False)
    return path


def load_manual_schedule_from_excel(path: str | Path, slabs: List[Slab]) -> List[int]:
    df = pd.read_excel(path)
    if "index" in df.columns:
        perm = [int(x) for x in df["index"].tolist()]
    elif "slab_id" in df.columns:
        slab_id_to_idx = {str(s.slab_id): int(s.index) for s in slabs}
        perm = [slab_id_to_idx[str(x)] for x in df["slab_id"].tolist()]
    else:
        raise ValueError("Excel must contain either 'index' or 'slab_id' column.")

    n = len(slabs)
    seen = set()
    cleaned: List[int] = []
    for x in perm:
        i = int(x)
        if 0 <= i < n and i not in seen:
            seen.add(i)
            cleaned.append(i)

    missing = [i for i in range(n) if i not in seen]
    cleaned.extend(missing)
    return cleaned[:n]


def plot_convergence(best_cost_history: List[float], run_dir: Path) -> None:
    if not best_cost_history:
        return
    plt.figure()
    plt.plot(best_cost_history)
    plt.xlabel("Generation")
    plt.ylabel("Best Cost")
    plt.title("GA Convergence (Best Cost)")
    out = run_dir / "convergence.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--slabs", type=str, default="data/slabs.xlsx")
    parser.add_argument("--process", type=str, default="data/process_params.json")
    parser.add_argument("--scenario", type=str, default="data/scenario.json")
    parser.add_argument("--base_dir", type=str, default="runs")
    parser.add_argument("--sheet", type=str, default=None)
    args = parser.parse_args()

    slab_excel_path = args.slabs
    process_params_path = args.process
    scenario_path = args.scenario
    base_dir = args.base_dir
    sheet_name = args.sheet

    slabs, process_params, scenario, calib = load_all_inputs(
        slab_excel_path=slab_excel_path,
        process_params_json_path=process_params_path,
        scenario_json_path=scenario_path,
        sheet_name=sheet_name or "Sheet1",
    )


    print("\nLoading Input Layer data...")
    print(f"Random seed: {getattr(scenario, 'seed', None)}")
    print(f"Loaded {len(slabs)} slabs from Excel.")
    print(f"Scenario: {scenario.name}")
    print(f"Description: {scenario.description}")
    print(
        "LLM options: "
        f"use_llm_init={scenario.llm.use_llm_init}, "
        f"use_llm_repair={scenario.llm.use_llm_repair}, "
        f"use_llm_diversification={scenario.llm.use_llm_diversification}, "
        f"init_n={scenario.llm.init_n}, "
        f"repair_every={scenario.llm.repair_every}, "
        f"repair_rate={scenario.llm.repair_rate}, "
        f"repair_random_frac={scenario.llm.repair_random_frac}, "
        f"max_repairs_per_gen={scenario.llm.max_repairs_per_gen}, "
        f"max_repairs_total={scenario.llm.max_repairs_total}, "
        f"repair_only_if_infeasible={scenario.llm.repair_only_if_infeasible}, "
        f"prompt_compact={scenario.llm.prompt_compact}"
    )
    print(f"Deadline calibration: {calib}")

    print("\nFirst 5 slabs:")
    for s in slabs[:5]:
        print(f"   {s}")

    run_id = generate_run_id()
    print(f"\nRun ID: {run_id}\n")

    run_dir = get_run_dir(run_id, base_dir=base_dir)

    metadata: Dict[str, Any] = {
        "run_id": run_id,
        "slab_excel_path": slab_excel_path,
        "process_params_path": process_params_path,
        "scenario_path": scenario_path,
        "scenario": json.loads(Path(scenario_path).read_text(encoding="utf-8")),
        "calibration": calib,
    }
    save_run_metadata(run_id, metadata, base_dir=base_dir)

    def llm_logger(kind: str, payload: Dict[str, Any]) -> None:
        from persistence import log_llm_event  # local import to avoid cycles
        log_llm_event(run_id, kind=str(kind), payload=dict(payload), base_dir=base_dir)

    def diversify_wrapper(slabs_, nsch, sc, gen, **kwargs):
        # inoltra i kwargs (base_perm, best_kpis, log_fn) al genai_layer
        return propose_new_schedules(
            slabs_,
            nsch,
            sc,
            gen,
            log_fn=kwargs.get("log_fn", llm_logger),
            base_perm=kwargs.get("base_perm"),
            best_kpis=kwargs.get("best_kpis"),
        )


    use_llm_init = bool(getattr(scenario.llm, "use_llm_init", False))
    use_llm_repair = bool(getattr(scenario.llm, "use_llm_repair", False))
    use_llm_diversification = bool(getattr(scenario.llm, "use_llm_diversification", False))

    diversify_every = int(getattr(scenario.ga, "diversify_every", 0) or 0)
    n_diversity = int(getattr(scenario.ga, "n_diversity", 0) or 0)

    best_perm, best_cost, best_kpis, best_history, history_rows = run_ga(
        slabs=slabs,
        process_params=process_params,
        scenario=scenario,
        pop_size=int(getattr(scenario.ga, "pop_size", 50)),
        max_generations=int(getattr(scenario.ga, "max_generations", 2000)),
        p_crossover=float(getattr(scenario.ga, "p_crossover", 0.95)),
        p_mutation=float(getattr(scenario.ga, "p_mutation", 0.35)),
        tournament_k=int(getattr(scenario.ga, "tournament_k", 3)),
        patience=int(getattr(scenario.ga, "patience", 200)),
        min_delta=float(getattr(scenario.ga, "min_delta", 5.0)),
        time_budget_seconds=float(getattr(scenario.ga, "time_budget_seconds", 0.0)),
        rel_patience=int(getattr(scenario.ga, "rel_patience", 0)),
        min_rel_improvement=float(getattr(scenario.ga, "min_rel_improvement", 0.0)),
        verbose=True,
        use_llm_init=use_llm_init,
        use_llm_repair=use_llm_repair,
        llm_init_fn=(lambda slabs_, nsch, sc: llm_init_population(slabs_, nsch, sc, log_fn=llm_logger))
        if use_llm_init
        else None,
        llm_repair_fn=(lambda perm, slabs_, sc, gen, kpis: llm_repair_schedule(perm, slabs_, sc, gen, kpis, log_fn=llm_logger))
        if use_llm_repair
        else None,
        repair_every=int(getattr(scenario.llm, "repair_every", 20)),
        repair_rate=float(getattr(scenario.llm, "repair_rate", 0.0)),
        repair_random_frac=float(getattr(scenario.llm, "repair_random_frac", 0.2)),
        use_llm_diversification=use_llm_diversification,
        llm_diversify_fn=diversify_wrapper if use_llm_diversification else None,
        diversify_every=diversify_every,
        n_diversity=n_diversity,

        # >>> FIX: IMPORTANTISSIMO per loggare repair_context/repair_result
        log_llm_fn=llm_logger,
    )


    save_run_summary(run_id, scenario, best_cost, best_history)
    save_history_csv(run_id, history_rows, base_dir=base_dir)

    best_sequence = [slabs[i] for i in best_perm]

    print(f"\nBest cost found by GA: {best_cost:.2f}\n")
    print("First 15 slabs in the current schedule:")
    for pos, s in enumerate(best_sequence[:15], start=1):
        print(f" {pos:2d}: {s}")

    # Explanation
    try:
        explanation = explain_schedule_with_llm(best_sequence, best_kpis, scenario, log_fn=llm_logger)
        print("\n===== LLM EXPLANATION OF CURRENT SCHEDULE =====\n")
        print(explanation)
        print("\n===============================================\n")
        save_llm_text(run_id, "schedule_explanation", explanation, base_dir=base_dir)
    except Exception as e:
        print(f"[WARNING] LLM explanation failed: {e}")
        explanation = explain_schedule_deterministic(best_sequence, best_kpis, scenario)
        print("\n===== DETERMINISTIC EXPLANATION OF CURRENT SCHEDULE =====\n")
        print(explanation)
        print("\n========================================================\n")

    # Export outputs
    schedule_path = save_schedule_excel(run_id, best_sequence, base_dir=base_dir)
    kpis_path = save_kpis_json(run_id, best_kpis, base_dir=base_dir)
    mes_path = export_schedule_to_mes_stub(run_id, best_sequence, base_dir=base_dir)
    plot_convergence(best_history, run_dir=run_dir)

    print(f"Current schedule cost: {best_cost:.2f}")
    print("Choose an action:")
    print("  [A] Accept schedule and export")
    print("  [M] Modify schedule via LLM (natural language request)")
    print("  [E] Edit schedule manually in Excel and reload")

    current_perm = best_perm
    current_sequence = best_sequence
    current_cost = best_cost
    current_kpis = best_kpis

    while True:
        choice = input("Your choice [A/M/E]: ").strip().upper()

        if choice == "A":
            print("\nSchedule accepted.")
            print(f"  Schedule saved to: {schedule_path}")
            print(f"  KPIs saved to:     {kpis_path}")
            print(f"  MES stub saved to: {mes_path}")
            log_operator_event(run_id, "accept", {"cost": float(current_cost)}, base_dir=base_dir)
            break

        elif choice == "M":
            req = input("\nWrite your modification request (natural language): ").strip()
            if not req:
                print("Empty request. Nothing done.\n")
                continue

            log_operator_event(run_id, "modify_request", {"text": req}, base_dir=base_dir)

            try:
                new_perm, meta = apply_operator_request_with_llm(
                    current_perm, slabs, scenario, req, log_fn=llm_logger
                )
            except Exception as e:
                print(f"[ERROR] LLM modify failed: {e}\n")
                continue

            if not new_perm or len(new_perm) != len(slabs):
                print("[WARNING] LLM returned an invalid schedule. No change.\n")
                continue

            current_perm = new_perm
            current_sequence = [slabs[i] for i in current_perm]
            current_cost, current_kpis = evaluate_sequence(current_sequence, process_params, scenario)

            print(f"\n[UPDATED] cost={current_cost:.2f}")
            save_schedule_excel(run_id, current_sequence, base_dir=base_dir)
            save_kpis_json(run_id, current_kpis, base_dir=base_dir)
            export_schedule_to_mes_stub(run_id, current_sequence, base_dir=base_dir)

            try:
                current_explanation = explain_schedule_with_llm(
                    current_sequence, current_kpis, scenario, log_fn=llm_logger
                )
                print("\n===== LLM EXPLANATION OF MODIFIED SCHEDULE =====\n")
                print(current_explanation)
                print("\n================================================\n")
                save_llm_text(run_id, "schedule_explanation_modified", current_explanation, base_dir=base_dir)
            except Exception as e:
                print(f"[WARNING] Explanation for modified schedule failed: {e}")

        elif choice == "E":
            path = export_schedule_to_excel_for_manual(run_id, slabs, current_perm, base_dir=base_dir)
            print(f"\nManual edit file saved: {path}")
            print("Edit it (reorder rows) and save, then press Enter here to reload it.")
            input("Press Enter to reload...")

            try:
                new_perm = load_manual_schedule_from_excel(path, slabs)
                current_perm = new_perm
                current_sequence = [slabs[i] for i in current_perm]
                current_cost, current_kpis = evaluate_sequence(current_sequence, process_params, scenario)

                print(f"\n[MANUAL RELOAD] cost={current_cost:.2f}")
                save_schedule_excel(run_id, current_sequence, base_dir=base_dir)
                save_kpis_json(run_id, current_kpis, base_dir=base_dir)
                export_schedule_to_mes_stub(run_id, current_sequence, base_dir=base_dir)

                log_operator_event(run_id, "manual_reload", {"cost": float(current_cost)}, base_dir=base_dir)

                try:
                    current_explanation = explain_schedule_with_llm(
                        current_sequence, current_kpis, scenario, log_fn=llm_logger
                    )
                    print("\n===== LLM EXPLANATION OF MANUALLY EDITED SCHEDULE =====\n")
                    print(current_explanation)
                    print("\n=======================================================\n")
                    save_llm_text(run_id, "schedule_explanation", current_explanation, base_dir=base_dir)
                except Exception as e:
                    print(f"[WARNING] Explanation for manual schedule failed: {e}")

            except Exception as e:
                print(f"[ERROR] Failed to reload manual schedule: {e}\n")

        else:
            print("Invalid choice, please select A, M or E.\n")


if __name__ == "__main__":
    main()
