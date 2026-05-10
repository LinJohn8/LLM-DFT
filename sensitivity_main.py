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
)
from dft_ai_sim.data_processing import load_data, preprocess_data
from dft_ai_sim.io_utils import save_config_used, save_run_profile_txt
from dft_ai_sim.simulation import run_all_subjects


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
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="One-parameter-at-a-time sensitivity analysis runner")
    parser.add_argument("--input-csv", type=str, default=None)
    parser.add_argument("--env-file", type=str, default=".env")
    parser.add_argument("--max-subjects", type=int, default=None)
    parser.add_argument("--ai-mode", type=str, choices=["rule", "llm"], default=None)
    parser.add_argument(
        "--experiment-mode",
        type=str,
        choices=["human_only", "attention_only", "evaluation_only", "full_ai"],
        default=None,
    )
    parser.add_argument(
        "--llm-provider",
        type=str,
        choices=["deepseek", "minimax_openai", "minimax_anthropic"],
        default=None,
    )
    parser.add_argument("--scenario-name", type=str, choices=sorted(SCENARIO_LIBRARY.keys()), default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    args = parser.parse_args()

    base_config = SimulationConfig()
    base_config = load_config_from_env(base_config, env_file=args.env_file)

    if args.ai_mode is not None:
        base_config = replace(base_config, ai_mode=args.ai_mode)
    if args.experiment_mode is not None:
        base_config = replace(base_config, experiment_mode=args.experiment_mode)
    if args.scenario_name is not None:
        base_config = replace(base_config, scenario_name=args.scenario_name)
    if args.max_subjects is not None:
        base_config = replace(base_config, max_subjects=max(0, args.max_subjects))
    if args.num_workers is not None:
        base_config = replace(base_config, num_workers=max(1, args.num_workers))
    if args.llm_provider is not None:
        base_config = replace(base_config, llm_provider=args.llm_provider)

    if base_config.ai_mode == "llm":
        selected_provider = _select_llm_provider_by_env_keys(base_config)
        base_config = replace(base_config, llm_provider=selected_provider)

    scenario_config = build_scenario_config(base_config.scenario_name)
    input_csv = Path(args.input_csv or base_config.default_input_csv)
    raw_df = load_data(input_csv)
    processed_df = preprocess_data(raw_df)
    if base_config.max_subjects > 0:
        processed_df = processed_df.head(base_config.max_subjects).copy()

    if processed_df.empty:
        raise SystemExit("No data available after preprocessing.")

    suffix = f"sensitivity-{base_config.ai_mode}-{base_config.experiment_mode}"
    output_root = Path(base_config.default_output_dir)
    run_root = _create_incremental_output_dir(output_root, suffix)
    analysis_dir = run_root / "analysis" / "sensitivity"
    runs_dir = analysis_dir / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)

    summary_rows: List[Dict[str, object]] = []
    baseline_values = {
        "gamma_h": float(base_config.gamma_h),
        "lambda_h": float(base_config.lambda_h),
        "beta_0": float(base_config.beta_0),
        "decision_threshold": float(base_config.decision_threshold),
    }

    total_cases = sum(len(v) for v in SENSITIVITY_GRID.values())
    case_idx = 0

    for param_name, values in SENSITIVITY_GRID.items():
        for value in values:
            case_idx += 1
            scan_config = replace(base_config)
            if param_name == "gamma_h":
                scan_config = replace(scan_config, gamma_h=float(value))
            elif param_name == "lambda_h":
                scan_config = replace(scan_config, lambda_h=float(value))
            elif param_name == "beta_0":
                scan_config = replace(scan_config, beta_0=float(value))
            elif param_name == "decision_threshold":
                scan_config = replace(scan_config, decision_threshold=float(value))
            else:
                continue

            tag = f"{param_name}_{value:.4f}".replace(".", "p")
            case_dir = runs_dir / tag
            case_dir.mkdir(parents=True, exist_ok=True)

            print(f"[{case_idx}/{total_cases}] scanning {param_name}={value}")
            case_metrics = _run_scan_case(
                processed_df=processed_df,
                scenario_config=scenario_config,
                config=scan_config,
                run_output_dir=case_dir,
            )

            summary_rows.append(
                {
                    "parameter_name": param_name,
                    "parameter_value": float(value),
                    "baseline_value": baseline_values[param_name],
                    "ai_mode": scan_config.ai_mode,
                    "experiment_mode": scan_config.experiment_mode,
                    "num_subjects": case_metrics["num_subjects"],
                    "mean_decision_round": case_metrics["mean_decision_round"],
                    "final_choice_distribution": case_metrics["final_choice_distribution"],
                    "mean_attention_shift": case_metrics["mean_attention_shift"],
                    "mean_evaluation_revision": case_metrics["mean_evaluation_revision"],
                    "mean_preference_margin": case_metrics["mean_preference_margin"],
                    "run_folder": str(case_dir),
                }
            )

    summary_df = pd.DataFrame(summary_rows)
    summary_path = analysis_dir / "sensitivity_summary.csv"
    summary_df.to_csv(summary_path, index=False, encoding="utf-8-sig")

    save_config_used(base_config.to_safe_dict(), scenario_config, run_root)
    save_run_profile_txt(base_config, scenario_config, run_root)

    print("Sensitivity analysis completed.")
    print(f"Output root: {run_root}")
    print(f"Sensitivity summary: {summary_path}")


if __name__ == "__main__":
    main()

