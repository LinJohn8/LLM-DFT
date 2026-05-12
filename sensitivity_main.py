from __future__ import annotations

import argparse
import json
import re
from dataclasses import replace
from pathlib import Path
from typing import Dict, List

import pandas as pd

from dft_ai_sim.config import (
    SCENARIO_LIBRARY,
    SENSITIVITY_GRID,
    SimulationConfig,
    build_scenario_config,
    load_config_from_env,
    resolve_scenario_name,
)
from dft_ai_sim.data_processing import load_data, preprocess_data
from dft_ai_sim.analysis_pipeline import plot_parameter_heatmaps, run_full_analysis_pipeline
from dft_ai_sim.io_utils import save_config_used, save_run_profile_txt
from dft_ai_sim.simulation import run_all_subjects


PAIRWISE_SENSITIVITY_SCANS = {
    "gamma_lambda": {
        "gamma_h": [0.03, 0.06, 0.10, 0.15],
        "lambda_h": [0.10, 0.15, 0.22, 0.30],
    },
    "beta_threshold": {
        "beta_0": [0.15, 0.22, 0.28, 0.35, 0.45],
        "decision_threshold": [0.75, 0.80, 0.85, 0.90],
    },
    "phi_noise": {
        "phi_h": [0.75, 0.80, 0.85],
        "noise_scale": [0.03, 0.05, 0.08],
    },
}


def _select_llm_provider_by_env_keys(config: SimulationConfig) -> str:
    has_deepseek = bool(str(config.deepseek_api_key).strip())
    has_minimax_openai = bool(str(config.minimax_openai_api_key).strip())
    has_minimax_anthropic = bool(str(config.minimax_anthropic_api_key).strip())
    has_minimax = has_minimax_openai or has_minimax_anthropic

    if has_deepseek:
        return "deepseek"
    if has_minimax_openai:
        return "minimax_openai"
    if has_minimax_anthropic:
        return "minimax_anthropic"
    if not has_deepseek and not has_minimax:
        raise RuntimeError(
            "AI mode is 'llm' but no AI key found. Please set DEEPSEEK_API_KEY or MINIMAX_*_API_KEY in .env."
        )
    raise RuntimeError("Unable to resolve LLM provider from environment keys.")


def _safe_tag(text: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "-", str(text).strip())
    cleaned = re.sub(r"-+", "-", cleaned).strip("-_")
    return cleaned or "unknown"


def _extract_output_index(folder_name: str) -> int:
    match = re.match(r"^output(\d+)(?:_.*)?$", folder_name)
    if not match:
        return -1
    return int(match.group(1))


def _create_incremental_output_dir(base_dir: Path, suffix: str) -> Path:
    base_dir.mkdir(parents=True, exist_ok=True)
    max_idx = 0
    for child in base_dir.iterdir():
        if not child.is_dir():
            continue
        idx = _extract_output_index(child.name)
        if idx >= 0:
            max_idx = max(max_idx, idx)
    run_dir = base_dir / f"output{max_idx + 1}_{_safe_tag(suffix)}"
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir


def _choice_distribution_json(final_results: List[Dict[str, object]]) -> str:
    if not final_results:
        return "{}"
    df = pd.DataFrame(final_results)
    if df.empty or "final_choice" not in df.columns:
        return "{}"
    dist = df.groupby("final_choice").size().sort_index().to_dict()
    return json.dumps(dist, ensure_ascii=False)


def _run_scan_case(
    processed_df: pd.DataFrame,
    scenario_config: Dict[str, object],
    config: SimulationConfig,
    run_output_dir: Path,
) -> Dict[str, object]:
    bundle = run_all_subjects(
        df=processed_df,
        scenario_config=scenario_config,
        config=config,
        output_dir=run_output_dir,
    )
    save_config_used(config.to_safe_dict(), scenario_config, run_output_dir)
    save_run_profile_txt(config, scenario_config, run_output_dir)

    mechanism_path = Path(bundle["paths"]["mechanism_metrics"])
    mechanism_df = pd.read_csv(mechanism_path) if mechanism_path.exists() else pd.DataFrame()
    autonomy_path = Path(bundle["paths"].get("autonomy_metrics", run_output_dir / "analysis" / "autonomy_metrics.csv"))
    autonomy_df = pd.read_csv(autonomy_path) if autonomy_path.exists() else pd.DataFrame()
    final_results = bundle.get("final_results", [])
    final_df = pd.DataFrame(final_results)

    if final_df.empty:
        return {
            "num_subjects": 0,
            "mean_decision_round": float("nan"),
            "final_choice_distribution": "{}",
            "mean_attention_shift": float("nan"),
            "mean_evaluation_revision": float("nan"),
            "mean_preference_margin": float("nan"),
            "mean_AAC": float("nan"),
            "mean_EAC": float("nan"),
            "mean_HSR": float("nan"),
        }

    return {
        "num_subjects": int(final_df["subject_id"].nunique()),
        "mean_decision_round": float(pd.to_numeric(final_df["decision_round"], errors="coerce").mean()),
        "final_choice_distribution": _choice_distribution_json(final_results),
        "mean_attention_shift": float(
            pd.to_numeric(mechanism_df.get("attention_shift"), errors="coerce").mean()
        )
        if not mechanism_df.empty
        else float("nan"),
        "mean_evaluation_revision": float(
            pd.to_numeric(mechanism_df.get("evaluation_revision"), errors="coerce").mean()
        )
        if not mechanism_df.empty
        else float("nan"),
        "mean_preference_margin": float(
            pd.to_numeric(mechanism_df.get("preference_margin"), errors="coerce").mean()
        )
        if not mechanism_df.empty
        else float("nan"),
        "mean_AAC": float(pd.to_numeric(autonomy_df.get("AAC"), errors="coerce").mean())
        if not autonomy_df.empty
        else float("nan"),
        "mean_EAC": float(pd.to_numeric(autonomy_df.get("EAC"), errors="coerce").mean())
        if not autonomy_df.empty
        else float("nan"),
        "mean_HSR": float(pd.to_numeric(autonomy_df.get("HSR"), errors="coerce").mean())
        if not autonomy_df.empty
        else float("nan"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Sensitivity / robustness analysis runner")
    parser.add_argument("--input-csv", type=str, default=None)
    parser.add_argument("--env-file", type=str, default=".env")
    parser.add_argument("--max-subjects", type=int, default=None)
    parser.add_argument("--max-rounds", type=int, default=None)
    parser.add_argument("--ai-mode", type=str, choices=["rule", "llm"], default=None)
    parser.add_argument(
        "--experiment-mode",
        type=str,
        choices=["human_only", "attention_only", "evaluation_only", "full_ai"],
        default=None,
    )
    parser.add_argument("--feedback-mode", type=str, choices=["engineering", "paper"], default=None)
    parser.add_argument("--uncertainty-mode", type=str, choices=["legacy", "paper_aligned"], default=None)
    parser.add_argument(
        "--llm-provider",
        type=str,
        choices=["deepseek", "minimax_openai", "minimax_anthropic"],
        default=None,
    )
    parser.add_argument("--scenario-name", type=str, choices=sorted(list(SCENARIO_LIBRARY.keys()) + ["auto"]), default=None)
    parser.add_argument("--scenario-difficulty", type=str, choices=["low_conflict", "high_conflict"], default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--scan-mode", type=str, choices=["grid", "one_at_a_time"], default="grid")
    parser.add_argument("--scan-name", type=str, choices=["all", "gamma_lambda", "beta_threshold", "phi_noise"], default="all")
    parser.add_argument("--mapping-profile-version", type=str, choices=["equal_weight", "theory_weighted", "resource_light"], default=None)
    parser.add_argument("--ai-signal-stability-mode", type=str, choices=["stable", "volatile"], default=None)
    args = parser.parse_args()

    base_config = SimulationConfig()
    base_config = load_config_from_env(base_config, env_file=args.env_file)

    if args.ai_mode is not None:
        base_config = replace(base_config, ai_mode=args.ai_mode)
    if args.experiment_mode is not None:
        base_config = replace(base_config, experiment_mode=args.experiment_mode)
    if args.feedback_mode is not None:
        base_config = replace(base_config, feedback_mode=args.feedback_mode)
    if args.uncertainty_mode is not None:
        base_config = replace(base_config, uncertainty_mode=args.uncertainty_mode)
    if args.scenario_name is not None:
        base_config = replace(base_config, scenario_name=args.scenario_name)
    if args.scenario_difficulty is not None:
        base_config = replace(base_config, scenario_difficulty=args.scenario_difficulty)
    if args.max_subjects is not None:
        base_config = replace(base_config, max_subjects=max(0, args.max_subjects))
    if args.max_rounds is not None:
        base_config = replace(base_config, max_rounds=max(1, args.max_rounds))
    if args.num_workers is not None:
        base_config = replace(base_config, num_workers=max(1, args.num_workers))
    if args.llm_provider is not None:
        base_config = replace(base_config, llm_provider=args.llm_provider)
    if args.mapping_profile_version is not None:
        base_config = replace(base_config, mapping_profile_version=args.mapping_profile_version)
    if args.ai_signal_stability_mode is not None:
        base_config = replace(base_config, ai_signal_stability_mode=args.ai_signal_stability_mode)

    if base_config.ai_mode == "llm":
        selected_provider = _select_llm_provider_by_env_keys(base_config)
        base_config = replace(base_config, llm_provider=selected_provider)

    base_config = replace(
        base_config,
        scenario_name=resolve_scenario_name(base_config.scenario_name, base_config.scenario_difficulty),
    )
    scenario_config = build_scenario_config(base_config.scenario_name)
    input_csv = Path(args.input_csv or base_config.default_input_csv)
    raw_df = load_data(input_csv)
    processed_df = preprocess_data(raw_df)
    if base_config.max_subjects > 0:
        processed_df = processed_df.head(base_config.max_subjects).copy()

    if processed_df.empty:
        raise SystemExit("No data available after preprocessing.")

    suffix = f"sensitivity-{base_config.ai_mode}-{base_config.experiment_mode}"
    output_root = Path(base_config.default_output_dir) / "sensitivity_runs"
    run_root = _create_incremental_output_dir(output_root, suffix)
    analysis_dir = run_root / "analysis"
    sensitivity_dir = analysis_dir / "sensitivity"
    runs_dir = sensitivity_dir / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)

    summary_rows: List[Dict[str, object]] = []
    cases: List[Dict[str, float | str]] = []
    if args.scan_mode == "one_at_a_time":
        for param_name, values in SENSITIVITY_GRID.items():
            for value in values:
                cases.append({"scan_name": "one_at_a_time", param_name: float(value)})
    else:
        scan_items = PAIRWISE_SENSITIVITY_SCANS.items()
        if args.scan_name != "all":
            scan_items = [(args.scan_name, PAIRWISE_SENSITIVITY_SCANS[args.scan_name])]
        for scan_name, grid in scan_items:
            keys = list(grid.keys())
            for v1 in grid[keys[0]]:
                for v2 in grid[keys[1]]:
                    cases.append({"scan_name": scan_name, keys[0]: float(v1), keys[1]: float(v2)})

    for case_idx, case in enumerate(cases, start=1):
            scan_config = replace(base_config)
            for param_name, value in case.items():
                if param_name == "scan_name":
                    continue
                scan_config = replace(scan_config, **{param_name: float(value)})

            run_id = f"run_{case_idx:04d}_{case['scan_name']}"
            tag_items = [run_id] + [f"{k}_{v:.4f}".replace(".", "p") for k, v in case.items() if k != "scan_name"]
            case_dir = runs_dir / "_".join(tag_items)
            case_dir.mkdir(parents=True, exist_ok=True)

            print(f"[{case_idx}/{len(cases)}] scanning {case}")
            case_metrics = _run_scan_case(
                processed_df=processed_df,
                scenario_config=scenario_config,
                config=scan_config,
                run_output_dir=case_dir,
            )

            summary_rows.append(
                {
                    "run_id": run_id,
                    "scan_name": case["scan_name"],
                    "ai_mode": scan_config.ai_mode,
                    "experiment_mode": scan_config.experiment_mode,
                    "scenario_name": scan_config.scenario_name,
                    "feedback_mode": scan_config.feedback_mode,
                    "uncertainty_mode": scan_config.uncertainty_mode,
                    "gamma_h": float(scan_config.gamma_h),
                    "lambda_h": float(scan_config.lambda_h),
                    "beta_0": float(scan_config.beta_0),
                    "decision_threshold": float(scan_config.decision_threshold),
                    "phi_h": float(scan_config.phi_h),
                    "noise_scale": float(scan_config.noise_scale),
                    "num_subjects": case_metrics["num_subjects"],
                    "mean_decision_round": case_metrics["mean_decision_round"],
                    "final_choice_distribution": case_metrics["final_choice_distribution"],
                    "mean_attention_shift": case_metrics["mean_attention_shift"],
                    "mean_evaluation_revision": case_metrics["mean_evaluation_revision"],
                    "mean_preference_margin": case_metrics["mean_preference_margin"],
                    "mean_AAC": case_metrics["mean_AAC"],
                    "mean_EAC": case_metrics["mean_EAC"],
                    "mean_HSR": case_metrics["mean_HSR"],
                    "run_folder": str(case_dir),
                }
            )

    summary_df = pd.DataFrame(summary_rows)
    summary_path = sensitivity_dir / "sensitivity_summary.csv"
    summary_df.to_csv(summary_path, index=False, encoding="utf-8-sig")
    # Also expose the summary at analysis/sensitivity_summary.csv for quick access.
    summary_df.to_csv(analysis_dir / "sensitivity_summary.csv", index=False, encoding="utf-8-sig")
    plot_parameter_heatmaps(summary_path, sensitivity_dir / "figures")

    save_config_used(base_config.to_safe_dict(), scenario_config, run_root)
    save_run_profile_txt(base_config, scenario_config, run_root)
    run_full_analysis_pipeline(run_root)

    print("Sensitivity analysis completed.")
    print(f"Output root: {run_root}")
    print(f"Sensitivity summary: {summary_path}")


if __name__ == "__main__":
    main()
