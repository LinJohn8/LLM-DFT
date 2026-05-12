from __future__ import annotations

import argparse
import itertools
import re
from dataclasses import replace
from pathlib import Path
from typing import Dict, Iterable, List

import pandas as pd

from dft_ai_sim.analysis_pipeline import run_full_analysis_pipeline
from dft_ai_sim.config import (
    SCENARIO_LIBRARY,
    SimulationConfig,
    build_scenario_config,
    load_config_from_env,
)
from dft_ai_sim.data_processing import load_data, preprocess_data
from dft_ai_sim.io_utils import save_config_used, save_run_profile_txt
from dft_ai_sim.simulation import run_all_subjects


def _safe_tag(text: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "-", str(text).strip())
    cleaned = re.sub(r"-+", "-", cleaned).strip("-_")
    return cleaned or "unknown"


def _extract_output_index(folder_name: str) -> int:
    match = re.match(r"^output(\d+)(?:_.*)?$", folder_name)
    return int(match.group(1)) if match else -1


def _create_incremental_output_dir(base_dir: Path, suffix: str) -> Path:
    base_dir.mkdir(parents=True, exist_ok=True)
    max_idx = 0
    for child in base_dir.iterdir():
        if child.is_dir():
            max_idx = max(max_idx, _extract_output_index(child.name))
    run_dir = base_dir / f"output{max_idx + 1}_{_safe_tag(suffix)}"
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir


def _split_csv(raw: str) -> List[str]:
    return [x.strip() for x in str(raw).split(",") if x.strip()]


def _summarize_run(run_dir: Path, config: SimulationConfig) -> Dict[str, object]:
    final_path = run_dir / "final_results" / "final_results.csv"
    mechanism_path = run_dir / "analysis" / "mechanism_metrics.csv"
    autonomy_path = run_dir / "analysis" / "autonomy_metrics.csv"
    final_df = pd.read_csv(final_path) if final_path.exists() else pd.DataFrame()
    mechanism_df = pd.read_csv(mechanism_path) if mechanism_path.exists() else pd.DataFrame()
    autonomy_df = pd.read_csv(autonomy_path) if autonomy_path.exists() else pd.DataFrame()
    return {
        "run_folder": str(run_dir),
        "ai_mode": config.ai_mode,
        "experiment_mode": config.experiment_mode,
        "feedback_mode": config.feedback_mode,
        "uncertainty_mode": config.uncertainty_mode,
        "scenario_name": config.scenario_name,
        "mapping_profile_version": config.mapping_profile_version,
        "ai_signal_stability_mode": config.ai_signal_stability_mode,
        "num_subjects": int(final_df["subject_id"].nunique()) if "subject_id" in final_df.columns else 0,
        "mean_decision_round": float(pd.to_numeric(final_df.get("decision_round"), errors="coerce").mean())
        if not final_df.empty
        else float("nan"),
        "mean_attention_shift": float(pd.to_numeric(mechanism_df.get("attention_shift"), errors="coerce").mean())
        if not mechanism_df.empty
        else float("nan"),
        "mean_evaluation_revision": float(pd.to_numeric(mechanism_df.get("evaluation_revision"), errors="coerce").mean())
        if not mechanism_df.empty
        else float("nan"),
        "mean_AAC": float(pd.to_numeric(autonomy_df.get("AAC"), errors="coerce").mean())
        if not autonomy_df.empty
        else float("nan"),
        "mean_EAC": float(pd.to_numeric(autonomy_df.get("EAC"), errors="coerce").mean())
        if not autonomy_df.empty
        else float("nan"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Batch experiment runner for LLM-DFT platform")
    parser.add_argument("--env-file", type=str, default=".env")
    parser.add_argument("--input-csv", type=str, default=None)
    parser.add_argument("--max-subjects", type=int, default=10)
    parser.add_argument("--max-rounds", type=int, default=10)
    parser.add_argument("--num-workers", type=int, default=1)
    parser.add_argument("--ai-modes", type=str, default="rule")
    parser.add_argument("--experiment-modes", type=str, default="human_only,attention_only,evaluation_only,full_ai")
    parser.add_argument("--feedback-modes", type=str, default="engineering,paper")
    parser.add_argument("--uncertainty-modes", type=str, default="legacy,paper_aligned")
    parser.add_argument("--scenario-names", type=str, default="wellbeing_default,wellbeing_high_conflict")
    parser.add_argument("--mapping-profile-versions", type=str, default="equal_weight")
    parser.add_argument("--ai-signal-stability-modes", type=str, default="stable")
    args = parser.parse_args()

    base_config = load_config_from_env(SimulationConfig(), env_file=args.env_file)
    base_config = replace(
        base_config,
        max_subjects=max(0, int(args.max_subjects)),
        max_rounds=max(1, int(args.max_rounds)),
        num_workers=max(1, int(args.num_workers)),
    )

    raw_df = load_data(Path(args.input_csv or base_config.default_input_csv))
    processed_df = preprocess_data(raw_df)
    if base_config.max_subjects > 0:
        processed_df = processed_df.head(base_config.max_subjects).copy()

    batch_root = _create_incremental_output_dir(Path(base_config.default_output_dir) / "batch_runs", "batch")
    run_rows: List[Dict[str, object]] = []

    grid = itertools.product(
        _split_csv(args.ai_modes),
        _split_csv(args.experiment_modes),
        _split_csv(args.feedback_modes),
        _split_csv(args.uncertainty_modes),
        _split_csv(args.scenario_names),
        _split_csv(args.mapping_profile_versions),
        _split_csv(args.ai_signal_stability_modes),
    )
    cases = list(grid)
    for idx, (ai_mode, experiment_mode, feedback_mode, uncertainty_mode, scenario_name, mapping_version, stability_mode) in enumerate(cases, start=1):
        if scenario_name not in SCENARIO_LIBRARY:
            print(f"[skip] unknown scenario_name={scenario_name}")
            continue
        config = replace(
            base_config,
            ai_mode=ai_mode,
            experiment_mode=experiment_mode,
            feedback_mode=feedback_mode,
            uncertainty_mode=uncertainty_mode,
            scenario_name=scenario_name,
            mapping_profile_version=mapping_version,
            ai_signal_stability_mode=stability_mode,
        )
        scenario_config = build_scenario_config(config.scenario_name)
        case_name = f"{idx:03d}_{ai_mode}_{experiment_mode}_{feedback_mode}_{uncertainty_mode}_{scenario_name}"
        run_dir = batch_root / _safe_tag(case_name)
        run_dir.mkdir(parents=True, exist_ok=True)
        print(f"[{idx}/{len(cases)}] {case_name}")
        run_all_subjects(processed_df, scenario_config, config, run_dir)
        save_config_used(config.to_safe_dict(), scenario_config, run_dir)
        save_run_profile_txt(config, scenario_config, run_dir)
        run_full_analysis_pipeline(run_dir)
        run_rows.append(_summarize_run(run_dir, config))

    analysis_dir = batch_root / "analysis"
    analysis_dir.mkdir(parents=True, exist_ok=True)
    summary_path = analysis_dir / "batch_summary.csv"
    pd.DataFrame(run_rows).to_csv(summary_path, index=False, encoding="utf-8-sig")
    print("Batch experiments completed.")
    print(f"Batch root: {batch_root}")
    print(f"Batch summary: {summary_path}")


if __name__ == "__main__":
    main()
