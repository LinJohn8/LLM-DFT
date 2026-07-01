from __future__ import annotations

import argparse
import re
from dataclasses import replace
from pathlib import Path

from dft_ai_sim.config import (
    SCENARIO_LIBRARY,
    SimulationConfig,
    build_scenario_config,
    load_config_from_env,
    resolve_scenario_name,
)
from dft_ai_sim.data_processing import load_data, preprocess_data
from dft_ai_sim.io_utils import save_config_used, save_run_profile_txt
from dft_ai_sim.analysis_pipeline import run_full_analysis_pipeline
from dft_ai_sim.simulation import run_all_subjects


def _select_llm_provider_by_env_keys(config: SimulationConfig) -> str:
    """
    按用户指定优先级自动选择 LLM provider：
    1) 有 deepseek 和 minimax -> deepseek
    2) 只有 deepseek -> deepseek
    3) 只有 minimax -> minimax（优先 openai 兼容，其次 anthropic 兼容）
    4) 都没有 -> 抛错并阻止运行
    """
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


def _build_model_suffix(config: SimulationConfig) -> str:
    ai_mode = str(getattr(config, "ai_mode", "rule")).strip().lower()
    if ai_mode == "llm":
        provider = _safe_tag(str(getattr(config, "llm_provider", "unknown")).lower())
        return f"llm-{provider}"
    return "rule"


def _extract_output_index(folder_name: str) -> int:
    match = re.match(r"^output(\d+)(?:_.*)?$", folder_name)
    if not match:
        return -1
    return int(match.group(1))


def _create_incremental_output_dir(base_dir: Path, suffix: str) -> Path:
    """
    功能说明:
    在固定输出根目录下创建递增子目录：output1_suffix/output2_suffix/...。
    """
    base_dir.mkdir(parents=True, exist_ok=True)
    max_idx = 0

    for child in base_dir.iterdir():
        if not child.is_dir():
            continue
        idx = _extract_output_index(child.name)
        if idx >= 0:
            max_idx = max(max_idx, idx)

    safe_suffix = _safe_tag(suffix)
    run_dir = base_dir / f"output{max_idx + 1}_{safe_suffix}"
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir


def main() -> None:
    """
    功能说明:
    仿真运行入口：读取数据并执行完整仿真，输出到 outputs/outputN_模型标签。

    核心扩展：
    - 支持 rule / llm 两种 AI 信号模式。
    - 支持 deepseek / minimax_openai / minimax_anthropic provider 选择。
    - 支持从 .env 加载运行配置。
    """
    parser = argparse.ArgumentParser(description="DFT + AI simulation runner")
    parser.add_argument(
        "--input-csv",
        type=str,
        default=None,
        help="Path to the wellbeing CSV file",
    )
    parser.add_argument(
        "--max-subjects",
        type=int,
        default=None,
        help="Optional row limit for quick tests (0 or negative means ALL)",
    )
    parser.add_argument(
        "--subject-start",
        type=int,
        default=1,
        help="1-based start row for subject slicing (default: 1)",
    )
    parser.add_argument(
        "--max-rounds",
        type=int,
        default=None,
        help="Override maximum rounds",
    )
    parser.add_argument(
        "--decision-threshold",
        type=float,
        default=None,
        help="Override decision threshold",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=None,
        help="Sample-level thread workers (>=1)",
    )
    parser.add_argument(
        "--stop-file",
        type=str,
        default=None,
        help="Graceful stop signal file path; create this file during run to stop and save partial results",
    )
    parser.add_argument(
        "--random-seed",
        type=int,
        default=None,
        help="Override random seed",
    )
    parser.add_argument(
        "--scenario-name",
        type=str,
        choices=sorted(list(SCENARIO_LIBRARY.keys()) + ["auto"]),
        default=None,
        help="Scenario key in dft_ai_sim.config.SCENARIO_LIBRARY",
    )
    parser.add_argument(
        "--scenario-difficulty",
        type=str,
        choices=["low_conflict", "high_conflict"],
        default=None,
        help="Scenario difficulty shortcut used when --scenario-name auto",
    )
    parser.add_argument(
        "--env-file",
        type=str,
        default=".env",
        help="Environment file path for runtime config",
    )
    parser.add_argument(
        "--ai-mode",
        type=str,
        choices=["rule", "llm"],
        default=None,
        help="AI signal generation mode",
    )
    parser.add_argument(
        "--experiment-mode",
        type=str,
        choices=["human_only", "attention_only", "evaluation_only", "full_ai"],
        default=None,
        help="Mechanism isolation mode",
    )
    parser.add_argument(
        "--feedback-mode",
        type=str,
        choices=["engineering", "paper"],
        default=None,
        help="Feedback matrix construction mode",
    )
    parser.add_argument(
        "--uncertainty-mode",
        type=str,
        choices=["legacy", "paper_aligned"],
        default=None,
        help="Local uncertainty construction mode",
    )
    parser.add_argument(
        "--mapping-profile-version",
        type=str,
        choices=["equal_weight", "theory_weighted", "resource_light"],
        default=None,
        help="Attribute mapping operationalization version",
    )
    parser.add_argument(
        "--llm-generation-mode",
        type=str,
        choices=["split_calls", "unified_call"],
        default=None,
        help="LLM signal generation mode",
    )
    parser.add_argument(
        "--ai-signal-stability-mode",
        type=str,
        choices=["stable", "volatile"],
        default=None,
        help="AI signal stability condition",
    )
    parser.add_argument(
        "--llm-provider",
        type=str,
        choices=["deepseek", "minimax_openai", "minimax_anthropic"],
        default=None,
        help="Provider when ai-mode=llm",
    )
    parser.add_argument(
        "--prompt-version",
        type=str,
        default=None,
        help="Prompt version tag for audit logs",
    )
    parser.add_argument(
        "--no-llm-fallback",
        action="store_true",
        help="Disable fallback to rule-based provider when LLM call fails",
    )
    parser.add_argument(
        "--front",
        action="store_true",
        help="Start the local web front console instead of running a simulation",
    )
    parser.add_argument(
        "--front-host",
        type=str,
        default="127.0.0.1",
        help="Host for --front mode",
    )
    parser.add_argument(
        "--front-port",
        type=int,
        default=8765,
        help="Port for --front mode",
    )
    parser.add_argument(
        "--front-no-browser",
        action="store_true",
        help="Do not open the browser automatically in --front mode",
    )

    args = parser.parse_args()

    if args.front:
        from front.app import run_server

        run_server(
            host=args.front_host,
            port=args.front_port,
            open_browser=not args.front_no_browser,
        )
        return

    config = SimulationConfig()
    config = load_config_from_env(config, env_file=args.env_file)

    if args.max_rounds is not None:
        config = replace(config, max_rounds=args.max_rounds)
    if args.decision_threshold is not None:
        config = replace(config, decision_threshold=args.decision_threshold)
    if args.max_subjects is not None:
        config = replace(config, max_subjects=max(0, args.max_subjects))
    if args.num_workers is not None:
        config = replace(config, num_workers=max(1, args.num_workers))
    if args.stop_file is not None:
        config = replace(config, stop_signal_file=args.stop_file)
    if args.random_seed is not None:
        config = replace(config, random_seed=args.random_seed)
    if args.scenario_name is not None:
        config = replace(config, scenario_name=args.scenario_name)
    if args.scenario_difficulty is not None:
        config = replace(config, scenario_difficulty=args.scenario_difficulty)
    if args.ai_mode is not None:
        config = replace(config, ai_mode=args.ai_mode)
    if args.experiment_mode is not None:
        config = replace(config, experiment_mode=args.experiment_mode)
    if args.feedback_mode is not None:
        config = replace(config, feedback_mode=args.feedback_mode)
    if args.uncertainty_mode is not None:
        config = replace(config, uncertainty_mode=args.uncertainty_mode)
    if args.mapping_profile_version is not None:
        config = replace(config, mapping_profile_version=args.mapping_profile_version)
    if args.llm_generation_mode is not None:
        config = replace(config, llm_generation_mode=args.llm_generation_mode)
    if args.ai_signal_stability_mode is not None:
        config = replace(config, ai_signal_stability_mode=args.ai_signal_stability_mode)
    if args.llm_provider is not None:
        config = replace(config, llm_provider=args.llm_provider)
    if args.prompt_version is not None:
        config = replace(config, prompt_version=args.prompt_version)
    if args.no_llm_fallback:
        config = replace(config, llm_fallback_to_rule=False)

    if config.num_workers < 1:
        config = replace(config, num_workers=1)

    if config.ai_mode == "llm":
        try:
            selected_provider = _select_llm_provider_by_env_keys(config)
        except RuntimeError as exc:
            raise SystemExit(str(exc))

        # 按需求强制采用“基于 key 可用性”的 provider 选择策略。
        if args.llm_provider is not None and args.llm_provider != selected_provider:
            print(
                f"Note: --llm-provider={args.llm_provider} ignored by env-key policy; "
                f"selected provider is {selected_provider}."
            )
        config = replace(config, llm_provider=selected_provider)

    input_csv = Path(args.input_csv or config.default_input_csv)
    output_root = Path(config.default_output_dir)
    model_suffix = _build_model_suffix(config)
    output_dir = _create_incremental_output_dir(output_root, model_suffix)

    resolved_scenario_name = resolve_scenario_name(config.scenario_name, config.scenario_difficulty)
    config = replace(config, scenario_name=resolved_scenario_name)
    scenario_config = build_scenario_config(config.scenario_name)

    raw_df = load_data(input_csv)
    processed_df = preprocess_data(raw_df)

    subject_start = max(1, int(args.subject_start))
    start_idx = subject_start - 1
    total_subjects = len(processed_df)
    if start_idx >= total_subjects:
        raise SystemExit(
            f"--subject-start={subject_start} is out of range. Total available subjects: {total_subjects}."
        )

    if config.max_subjects > 0:
        end_idx = start_idx + config.max_subjects
        processed_df = processed_df.iloc[start_idx:end_idx].copy()
    else:
        end_idx = total_subjects
        processed_df = processed_df.iloc[start_idx:].copy()

    result_bundle = run_all_subjects(
        df=processed_df,
        scenario_config=scenario_config,
        config=config,
        output_dir=output_dir,
    )

    config_path = save_config_used(config.to_safe_dict(), scenario_config, output_dir)
    run_profile_path = save_run_profile_txt(config=config, scenario_config=scenario_config, output_dir=output_dir)
    paper_table_paths = run_full_analysis_pipeline(output_dir)

    print("Simulation completed.")
    print(f"Subjects processed: {len(processed_df)}")
    print(f"Subject slice (1-based): {subject_start}..{start_idx + len(processed_df)}")
    print(f"Scenario: {config.scenario_name}")
    print(f"AI mode: {config.ai_mode}")
    print(f"Experiment mode: {config.experiment_mode}")
    print(f"Feedback mode: {config.feedback_mode}")
    print(f"Uncertainty mode: {config.uncertainty_mode}")
    print(f"Mapping version: {config.mapping_profile_version}")
    print(f"LLM generation mode: {config.llm_generation_mode}")
    print(f"AI signal stability: {config.ai_signal_stability_mode}")
    print(f"LLM provider: {config.llm_provider}")
    print(f"Model suffix: {model_suffix}")
    print(f"num_workers: {config.num_workers}")
    print(f"stop_signal_file: {config.stop_signal_file}")
    print(f"Output root: {output_root}")
    print(f"Current run folder: {output_dir}")
    print(f"Final results: {result_bundle['paths']['final_results']}")
    print(f"Trajectory logs (wide): {result_bundle['paths']['trajectory_logs']}")
    print(f"Trajectory logs (long): {result_bundle['paths']['trajectory_logs_long']}")
    print(f"AI logs: {result_bundle['paths']['ai_logs']}")
    print(f"LLM audit logs: {result_bundle['paths']['llm_audit_logs']}")
    print(f"Validation summary: {result_bundle['paths']['validation_summary']}")
    print(f"Ablation summary: {result_bundle['paths']['ablation_summary']}")
    print(f"Mechanism metrics: {result_bundle['paths']['mechanism_metrics']}")
    print(f"Visualization data dir: {output_dir / 'visualization_data'}")
    print(f"Config used: {config_path}")
    print(f"Run profile: {run_profile_path}")
    print(f"Final paper tables dir: {output_dir / 'analysis' / 'final_paper_tables'}")
    if result_bundle.get("interrupted", False):
        print(f"Interrupted: True ({result_bundle.get('interrupt_reason', '')})")


if __name__ == "__main__":
    main()
