from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

from dft_ai_sim.config import (
    SCENARIO_LIBRARY,
    SimulationConfig,
    build_scenario_config,
    load_config_from_env,
)
from dft_ai_sim.data_processing import load_data, preprocess_data
from dft_ai_sim.io_utils import save_config_used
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


def _create_incremental_output_dir(base_dir: Path) -> Path:
    """
    功能说明:
    在固定输出根目录下创建递增子目录：output1/output2/...。
    """
    base_dir.mkdir(parents=True, exist_ok=True)
    prefix = "output"
    max_idx = 0

    for child in base_dir.iterdir():
        if not child.is_dir():
            continue
        if not child.name.startswith(prefix):
            continue
        suffix = child.name[len(prefix) :]
        if suffix.isdigit():
            max_idx = max(max_idx, int(suffix))

    run_dir = base_dir / f"{prefix}{max_idx + 1}"
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir


def main() -> None:
    """
    功能说明:
    仿真运行入口：读取数据并执行完整仿真，输出到 outputs/outputN。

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
        "--random-seed",
        type=int,
        default=None,
        help="Override random seed",
    )
    parser.add_argument(
        "--scenario-name",
        type=str,
        choices=sorted(SCENARIO_LIBRARY.keys()),
        default=None,
        help="Scenario key in dft_ai_sim.config.SCENARIO_LIBRARY",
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

    args = parser.parse_args()

    config = SimulationConfig()
    config = load_config_from_env(config, env_file=args.env_file)

    if args.max_rounds is not None:
        config = replace(config, max_rounds=args.max_rounds)
    if args.decision_threshold is not None:
        config = replace(config, decision_threshold=args.decision_threshold)
    if args.max_subjects is not None:
        config = replace(config, max_subjects=max(0, args.max_subjects))
    if args.random_seed is not None:
        config = replace(config, random_seed=args.random_seed)
    if args.scenario_name is not None:
        config = replace(config, scenario_name=args.scenario_name)
    if args.ai_mode is not None:
        config = replace(config, ai_mode=args.ai_mode)
    if args.llm_provider is not None:
        config = replace(config, llm_provider=args.llm_provider)
    if args.prompt_version is not None:
        config = replace(config, prompt_version=args.prompt_version)
    if args.no_llm_fallback:
        config = replace(config, llm_fallback_to_rule=False)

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
    output_dir = _create_incremental_output_dir(output_root)

    scenario_config = build_scenario_config(config.scenario_name)

    raw_df = load_data(input_csv)
    processed_df = preprocess_data(raw_df)

    if config.max_subjects > 0:
        processed_df = processed_df.head(config.max_subjects).copy()

    result_bundle = run_all_subjects(
        df=processed_df,
        scenario_config=scenario_config,
        config=config,
        output_dir=output_dir,
    )

    config_path = save_config_used(config.to_safe_dict(), scenario_config, output_dir)

    print("Simulation completed.")
    print(f"Subjects processed: {len(processed_df)}")
    print(f"Scenario: {config.scenario_name}")
    print(f"AI mode: {config.ai_mode}")
    print(f"LLM provider: {config.llm_provider}")
    print(f"Output root: {output_root}")
    print(f"Current run folder: {output_dir}")
    print(f"Final results: {result_bundle['paths']['final_results']}")
    print(f"Trajectory logs (wide): {result_bundle['paths']['trajectory_logs']}")
    print(f"Trajectory logs (long): {result_bundle['paths']['trajectory_logs_long']}")
    print(f"AI logs: {result_bundle['paths']['ai_logs']}")
    print(f"LLM audit logs: {result_bundle['paths']['llm_audit_logs']}")
    print(f"Validation summary: {result_bundle['paths']['validation_summary']}")
    print(f"Ablation summary: {result_bundle['paths']['ablation_summary']}")
    print(f"Visualization data dir: {output_dir / 'visualization_data'}")
    print(f"Config used: {config_path}")


if __name__ == "__main__":
    main()
