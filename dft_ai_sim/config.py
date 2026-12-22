from __future__ import annotations

import copy
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Tuple

ATTRIBUTE_NAMES: List[str] = [
    "health",
    "social",
    "achievement",
    "emotion",
    "resource",
]

ATTRIBUTE_MAPPING: Dict[str, List[str]] = {
    "health": ["FRUITS_VEGGIES", "BMI_RANGE", "DAILY_STEPS", "SLEEP_HOURS", "WEEKLY_MEDITATION"],
    "social": ["CORE_CIRCLE", "SUPPORTING_OTHERS", "SOCIAL_NETWORK", "DONATION", "PLACES_VISITED"],
    "achievement": ["ACHIEVEMENT", "TODO_COMPLETED", "FLOW", "PERSONAL_AWARDS", "LIVE_VISION"],
    "emotion": ["DAILY_STRESS", "DAILY_SHOUTING", "LOST_VACATION", "TIME_FOR_PASSION"],
    "resource": ["SUFFICIENT_INCOME", "AGE_RESOURCE"],
}

NEGATIVE_COLUMNS: List[str] = ["DAILY_STRESS", "DAILY_SHOUTING", "LOST_VACATION"]

# ===== Pre-run Scenario Library =====
# 最推荐修改区域：直接改 option 名称/描述/profile 即可做新实验，
# 不会改变论文核心动态机制。
SCENARIO_LIBRARY: Dict[str, Dict[str, object]] = {
    "wellbeing_default": {
        "attribute_names": ATTRIBUTE_NAMES,
        "options": [
            {
                "name": "Option_A",
                "description": "High-achievement / high-resource / high-pressure profile",
                "profile": {
                    "health": 0.58,
                    "social": 0.45,
                    "achievement": 0.90,
                    "emotion": 0.35,
                    "resource": 0.88,
                },
            },
            {
                "name": "Option_B",
                "description": "Balanced profile",
                "profile": {
                    "health": 0.72,
                    "social": 0.68,
                    "achievement": 0.70,
                    "emotion": 0.70,
                    "resource": 0.70,
                },
            },
            {
                "name": "Option_C",
                "description": "Social / passion / low-pressure profile",
                "profile": {
                    "health": 0.66,
                    "social": 0.86,
                    "achievement": 0.56,
                    "emotion": 0.88,
                    "resource": 0.58,
                },
            },
        ],
    },
    "career_paths_example": {
        "attribute_names": ATTRIBUTE_NAMES,
        "options": [
            {
                "name": "BigTech",
                "description": "High pay, high workload, fast growth",
                "profile": {
                    "health": 0.45,
                    "social": 0.40,
                    "achievement": 0.90,
                    "emotion": 0.35,
                    "resource": 0.92,
                },
            },
            {
                "name": "PublicService",
                "description": "Stable, moderate growth, balanced lifestyle",
                "profile": {
                    "health": 0.72,
                    "social": 0.62,
                    "achievement": 0.62,
                    "emotion": 0.76,
                    "resource": 0.72,
                },
            },
            {
                "name": "Freelance",
                "description": "Flexible and autonomous, higher uncertainty",
                "profile": {
                    "health": 0.66,
                    "social": 0.74,
                    "achievement": 0.68,
                    "emotion": 0.70,
                    "resource": 0.52,
                },
            },
        ],
    },
    "wellbeing_high_conflict": {
        "attribute_names": ATTRIBUTE_NAMES,
        "options": [
            {
                "name": "Option_A",
                "description": "Achievement-resource leaning but emotionally costly",
                "profile": {
                    "health": 0.62,
                    "social": 0.58,
                    "achievement": 0.76,
                    "emotion": 0.54,
                    "resource": 0.74,
                },
            },
            {
                "name": "Option_B",
                "description": "Balanced but less distinctive profile",
                "profile": {
                    "health": 0.66,
                    "social": 0.64,
                    "achievement": 0.65,
                    "emotion": 0.65,
                    "resource": 0.66,
                },
            },
            {
                "name": "Option_C",
                "description": "Social-emotional leaning but resource constrained",
                "profile": {
                    "health": 0.64,
                    "social": 0.75,
                    "achievement": 0.56,
                    "emotion": 0.76,
                    "resource": 0.57,
                },
            },
        ],
    },
}

# One-parameter-at-a-time robustness scan grid (not for automatic optimization).
SENSITIVITY_GRID: Dict[str, List[float]] = {
    "gamma_h": [0.03, 0.06, 0.10, 0.15],
    "lambda_h": [0.10, 0.15, 0.22, 0.30],
    "beta_0": [0.15, 0.22, 0.28, 0.35, 0.45],
    "decision_threshold": [0.75, 0.80, 0.85, 0.90],
}


@dataclass
class SimulationConfig:
    """Centralized configuration for the human-AI DFT simulation project."""

    # ===== Pre-run configurable parameters (safe quick experiment controls) =====
    scenario_name: str = "wellbeing_default"
    experiment_mode: str = "full_ai"  # human_only | attention_only | evaluation_only | full_ai
    decision_threshold: float = 0.85
    max_rounds: int = 25
    # 0 表示处理全部样本（ALL）
    max_subjects: int = 0
    # 样本级并行线程数（每个样本内部仍是单线程轮次更新）
    num_workers: int = 2
    # 运行中检测到该文件存在时，触发“停止继续提交新样本并保存已完成结果”
    stop_signal_file: str = ".stop_run"
    # rule | llm
    ai_mode: str = "rule"
    random_seed: int = 42

    # ===== Method parameters (do not change for quick experiment) =====
    gamma_h: float = 0.06
    lambda_h: float = 0.22
    beta_0: float = 0.28
    phi_h: float = 0.80
    theta_h: float = 0.40
    noise_scale: float = 0.05
    feedback_mode: str = "engineering"  # engineering | paper
    uncertainty_mode: str = "legacy"  # legacy | paper_aligned
    mapping_profile_version: str = "equal_weight"  # equal_weight | theory_weighted | resource_light
    llm_generation_mode: str = "split_calls"  # split_calls | unified_call
    ai_signal_stability_mode: str = "stable"  # stable | volatile
    scenario_difficulty: str = "low_conflict"  # low_conflict | high_conflict
    alpha_h: float = 0.80
    delta_h: float = 3.0

    uncertainty_diff_weight: float = 0.55
    uncertainty_conf_weight: float = 0.20
    uncertainty_history_weight: float = 0.15
    uncertainty_disagreement_weight: float = 0.45
    uncertainty_ambiguity_weight: float = 0.25

    prior_certainty_threshold: float = 0.50
    prior_attention_weight: float = 0.30
    prior_uncertainty_weight: float = 0.35
    prior_preference_weight: float = 0.35

    ai_salience_round_decay: float = 0.85
    ai_confidence_temperature: float = 6.0
    ai_volatile_salience_noise: float = 0.10
    ai_volatile_evaluation_noise: float = 0.08
    ai_volatile_confidence_noise: float = 0.08

    min_attention: float = 1e-8
    csv_encoding: str = "utf-8"

    # AI provider/runtime control
    llm_provider: str = "deepseek"  # deepseek | minimax_openai | minimax_anthropic
    llm_fallback_to_rule: bool = True
    prompt_version: str = "v1"

    # LLM runtime controls
    llm_timeout_sec: int = 60
    llm_max_retries: int = 3
    llm_retry_backoff_sec: float = 1.5
    llm_temperature: float = 0.2
    # LLM 级并发上限（同一 provider 共享），超过会自动排队等待。
    llm_max_concurrency: int = 5
    # 当识别为限流/并发不足/429 类错误时，最小等待秒数。
    llm_rate_limit_wait_sec: float = 8.0

    # DeepSeek
    deepseek_api_key: str = ""
    deepseek_base_url: str = "https://api.deepseek.com"
    deepseek_model: str = "deepseek-v4-flash"
    # DeepSeek 思考模式开关：enabled | disabled
    deepseek_thinking_type: str = "disabled"

    # MiniMax via OpenAI-compatible API
    minimax_openai_api_key: str = ""
    minimax_openai_base_url: str = ""
    minimax_openai_model: str = "MiniMax-M2.7"
    minimax_reasoning_split: bool = True

    # MiniMax via Anthropic-compatible API
    minimax_anthropic_api_key: str = ""
    minimax_anthropic_base_url: str = ""
    minimax_anthropic_model: str = "MiniMax-M2.7"
    minimax_anthropic_max_tokens: int = 1000

    default_input_csv: str = str(
        Path("data_source") / "Wellbeing_and_lifestyle_data_Kaggle_sorted.csv"
    )
    default_output_dir: str = "outputs"

    # Explicit overrides for the research runner. None uses the historical mode.
    use_ai_attention: bool | None = None
    use_ai_evaluation: bool | None = None
    use_ai_uncertainty: bool | None = None
    coupling_mode: str = "dynamic"
    feedback_enabled: bool = True
    fixed_initial_feedback: bool = False
    fixed_ai_evaluation: bool = False
    signal_noise_enabled: bool = False
    signal_noise_distribution: str = "gaussian"
    signal_noise_scale: float = 0.0
    ai_signal_scale: float = 1.0
    llm_requests_per_minute: float | None = None
    sampling_batch_id: int = 0
    replicate_id: int = 0

    def to_dict(self) -> Dict[str, object]:
        """Convert dataclass config into a JSON-serializable dictionary."""
        return asdict(self)

    def to_safe_dict(self) -> Dict[str, object]:
        """Return config dict with secrets redacted for artifact export."""
        data = asdict(self)
        for key in [
            "deepseek_api_key",
            "minimax_openai_api_key",
            "minimax_anthropic_api_key",
        ]:
            if data.get(key):
                data[key] = "***REDACTED***"
        return data


def _parse_bool(raw: str | None, default: bool) -> bool:
    if raw is None:
        return default
    val = raw.strip().lower()
    if val in {"1", "true", "yes", "y", "on"}:
        return True
    if val in {"0", "false", "no", "n", "off"}:
        return False
    return default


def _parse_int(raw: str | None, default: int) -> int:
    if raw is None:
        return default
    try:
        return int(raw)
    except Exception:
        return default


def _parse_float(raw: str | None, default: float) -> float:
    if raw is None:
        return default
    try:
        return float(raw)
    except Exception:
        return default


def load_config_from_env(config: SimulationConfig, env_file: str | Path = ".env") -> SimulationConfig:
    """
    功能说明:
    从 .env / 环境变量加载配置覆盖。

    输入参数说明:
    - config: 基础配置对象。
    - env_file: .env 文件路径。

    输出说明:
    - 返回覆盖后的配置对象。

    核心逻辑说明:
    - 尝试使用 python-dotenv 读取 env_file。
    - 再从 os.environ 抽取关键字段覆盖到配置对象。
    """
    env_path = Path(env_file)
    try:
        from dotenv import load_dotenv

        load_dotenv(dotenv_path=env_path if env_path.exists() else None, override=False)
    except Exception:
        # 若未安装 python-dotenv，仍允许直接使用系统环境变量。
        pass

    config.ai_mode = os.getenv("AI_MODE", config.ai_mode).strip().lower()
    config.experiment_mode = os.getenv("EXPERIMENT_MODE", config.experiment_mode).strip().lower()
    config.llm_provider = os.getenv("LLM_PROVIDER", config.llm_provider).strip().lower()
    config.llm_fallback_to_rule = _parse_bool(
        os.getenv("LLM_FALLBACK_TO_RULE"), config.llm_fallback_to_rule
    )
    config.prompt_version = os.getenv("PROMPT_VERSION", config.prompt_version)

    config.llm_timeout_sec = _parse_int(os.getenv("LLM_TIMEOUT_SEC"), config.llm_timeout_sec)
    config.llm_max_retries = _parse_int(os.getenv("LLM_MAX_RETRIES"), config.llm_max_retries)
    config.llm_retry_backoff_sec = _parse_float(
        os.getenv("LLM_RETRY_BACKOFF_SEC"), config.llm_retry_backoff_sec
    )
    config.llm_temperature = _parse_float(os.getenv("LLM_TEMPERATURE"), config.llm_temperature)
    config.llm_max_concurrency = _parse_int(
        os.getenv("LLM_MAX_CONCURRENCY"), config.llm_max_concurrency
    )
    config.llm_rate_limit_wait_sec = _parse_float(
        os.getenv("LLM_RATE_LIMIT_WAIT_SEC"), config.llm_rate_limit_wait_sec
    )

    config.deepseek_api_key = os.getenv("DEEPSEEK_API_KEY", config.deepseek_api_key)
    config.deepseek_base_url = os.getenv("DEEPSEEK_BASE_URL", config.deepseek_base_url)
    config.deepseek_model = os.getenv("DEEPSEEK_MODEL", config.deepseek_model)
    config.deepseek_thinking_type = os.getenv(
        "DEEPSEEK_THINKING_TYPE", config.deepseek_thinking_type
    ).strip().lower()

    config.minimax_openai_api_key = os.getenv(
        "MINIMAX_OPENAI_API_KEY", config.minimax_openai_api_key
    )
    config.minimax_openai_base_url = os.getenv(
        "MINIMAX_OPENAI_BASE_URL", config.minimax_openai_base_url
    )
    config.minimax_openai_model = os.getenv("MINIMAX_OPENAI_MODEL", config.minimax_openai_model)
    config.minimax_reasoning_split = _parse_bool(
        os.getenv("MINIMAX_REASONING_SPLIT"), config.minimax_reasoning_split
    )

    config.minimax_anthropic_api_key = os.getenv(
        "MINIMAX_ANTHROPIC_API_KEY", config.minimax_anthropic_api_key
    )
    config.minimax_anthropic_base_url = os.getenv(
        "MINIMAX_ANTHROPIC_BASE_URL", config.minimax_anthropic_base_url
    )
    config.minimax_anthropic_model = os.getenv(
        "MINIMAX_ANTHROPIC_MODEL", config.minimax_anthropic_model
    )
    config.minimax_anthropic_max_tokens = _parse_int(
        os.getenv("MINIMAX_ANTHROPIC_MAX_TOKENS"), config.minimax_anthropic_max_tokens
    )

    config.decision_threshold = _parse_float(
        os.getenv("DECISION_THRESHOLD"), config.decision_threshold
    )
    config.feedback_mode = os.getenv("FEEDBACK_MODE", config.feedback_mode).strip().lower()
    config.uncertainty_mode = os.getenv("UNCERTAINTY_MODE", config.uncertainty_mode).strip().lower()
    config.mapping_profile_version = os.getenv(
        "MAPPING_PROFILE_VERSION", config.mapping_profile_version
    ).strip().lower()
    config.llm_generation_mode = os.getenv("LLM_GENERATION_MODE", config.llm_generation_mode).strip().lower()
    config.ai_signal_stability_mode = os.getenv(
        "AI_SIGNAL_STABILITY_MODE", config.ai_signal_stability_mode
    ).strip().lower()
    config.scenario_difficulty = os.getenv("SCENARIO_DIFFICULTY", config.scenario_difficulty).strip().lower()
    config.alpha_h = _parse_float(os.getenv("ALPHA_H"), config.alpha_h)
    config.delta_h = _parse_float(os.getenv("DELTA_H"), config.delta_h)
    config.uncertainty_disagreement_weight = _parse_float(
        os.getenv("UNCERTAINTY_DISAGREEMENT_WEIGHT"), config.uncertainty_disagreement_weight
    )
    config.uncertainty_history_weight = _parse_float(
        os.getenv("UNCERTAINTY_HISTORY_WEIGHT"), config.uncertainty_history_weight
    )
    config.uncertainty_ambiguity_weight = _parse_float(
        os.getenv("UNCERTAINTY_AMBIGUITY_WEIGHT"), config.uncertainty_ambiguity_weight
    )
    config.prior_certainty_threshold = _parse_float(
        os.getenv("PRIOR_CERTAINTY_THRESHOLD"), config.prior_certainty_threshold
    )
    config.ai_volatile_salience_noise = _parse_float(
        os.getenv("AI_VOLATILE_SALIENCE_NOISE"), config.ai_volatile_salience_noise
    )
    config.ai_volatile_evaluation_noise = _parse_float(
        os.getenv("AI_VOLATILE_EVALUATION_NOISE"), config.ai_volatile_evaluation_noise
    )
    config.ai_volatile_confidence_noise = _parse_float(
        os.getenv("AI_VOLATILE_CONFIDENCE_NOISE"), config.ai_volatile_confidence_noise
    )
    config.max_rounds = _parse_int(os.getenv("MAX_ROUNDS"), config.max_rounds)
    config.max_subjects = _parse_int(os.getenv("MAX_SUBJECTS"), config.max_subjects)
    config.num_workers = _parse_int(os.getenv("NUM_WORKERS"), config.num_workers)
    config.stop_signal_file = os.getenv("STOP_SIGNAL_FILE", config.stop_signal_file).strip()
    config.random_seed = _parse_int(os.getenv("RANDOM_SEED"), config.random_seed)
    config.scenario_name = os.getenv("SCENARIO_NAME", config.scenario_name).strip()

    if config.max_subjects < 0:
        config.max_subjects = 0
    if config.num_workers < 1:
        config.num_workers = 1
    if config.llm_max_concurrency < 1:
        config.llm_max_concurrency = 1
    if config.llm_rate_limit_wait_sec < 0:
        config.llm_rate_limit_wait_sec = 0.0
    if config.experiment_mode not in {"human_only", "attention_only", "evaluation_only", "full_ai"}:
        config.experiment_mode = "full_ai"
    if config.feedback_mode not in {"engineering", "paper"}:
        config.feedback_mode = "engineering"
    if config.uncertainty_mode not in {"legacy", "paper_aligned"}:
        config.uncertainty_mode = "legacy"
    if config.mapping_profile_version not in {"equal_weight", "theory_weighted", "resource_light"}:
        config.mapping_profile_version = "equal_weight"
    if config.llm_generation_mode not in {"split_calls", "unified_call"}:
        config.llm_generation_mode = "split_calls"
    if config.ai_signal_stability_mode not in {"stable", "volatile"}:
        config.ai_signal_stability_mode = "stable"
    if config.scenario_difficulty not in {"low_conflict", "high_conflict"}:
        config.scenario_difficulty = "low_conflict"

    return config


def _validate_scenario_config(scenario_config: Dict[str, object]) -> Dict[str, object]:
    """Validate scenario structure and score ranges."""
    attribute_names = list(scenario_config.get("attribute_names", ATTRIBUTE_NAMES))
    options = list(scenario_config.get("options", []))
    if not options:
        raise ValueError("Scenario config must contain at least one option.")

    attr_set = set(attribute_names)
    if attr_set != set(ATTRIBUTE_NAMES):
        raise ValueError(
            f"Scenario attributes must exactly match {ATTRIBUTE_NAMES}, got {attribute_names}."
        )

    for option in options:
        name = option.get("name", "")
        profile = option.get("profile", {})
        if not isinstance(profile, dict):
            raise ValueError(f"Option '{name}' profile must be a dict.")
        missing = [a for a in attribute_names if a not in profile]
        if missing:
            raise ValueError(f"Option '{name}' missing attributes: {missing}")
        for attr in attribute_names:
            val = float(profile[attr])
            if val < 0.0 or val > 1.0:
                raise ValueError(
                    f"Option '{name}' attribute '{attr}' must be in [0,1], got {val}."
                )
            profile[attr] = val
    scenario_config["attribute_names"] = attribute_names
    scenario_config["options"] = options
    return scenario_config


def build_scenario_config(scenario_name: str = "wellbeing_default") -> Dict[str, object]:
    """
    Build modular decision scenario by scenario_name.

    使用说明:
    - 推荐直接在 SCENARIO_LIBRARY 中修改 option 名称/描述/profile。
    - 该函数只负责按名称加载并校验配置，不改变核心算法。
    """
    key = scenario_name.strip()
    if key not in SCENARIO_LIBRARY:
        available = ", ".join(sorted(SCENARIO_LIBRARY.keys()))
        raise ValueError(f"Unknown scenario_name='{key}'. Available: {available}")
    scenario = copy.deepcopy(SCENARIO_LIBRARY[key])
    return _validate_scenario_config(scenario)


def resolve_scenario_name(scenario_name: str, scenario_difficulty: str = "low_conflict") -> str:
    """
    Resolve scenario name from explicit config plus difficulty shortcut.

    This is an experiment-design helper only. It does not change the DFT
    update equations; it selects which scenario profile enters initialization
    and AI signal generation.
    """
    if scenario_name and scenario_name != "auto":
        return scenario_name
    difficulty = str(scenario_difficulty).strip().lower()
    if difficulty == "high_conflict":
        return "wellbeing_high_conflict"
    return "wellbeing_default"


def auto_generate_scenarios(scenario_difficulty: str = "low_conflict") -> Dict[str, object]:
    """Return a validated built-in scenario for robustness/batch experiments."""
    return build_scenario_config(resolve_scenario_name("auto", scenario_difficulty))


def build_default_scenario_config(scenario_name: str = "wellbeing_default") -> Dict[str, object]:
    """
    Backward-compatible wrapper.
    """
    return build_scenario_config(scenario_name=scenario_name)


def get_scenario_matrix(scenario_config: Dict[str, object]) -> Tuple[List[str], List[str], object]:
    """
    Extract scenario matrix utilities used by multiple modules.

    Returns:
    - option_names: list[str]
    - attribute_names: list[str]
    - matrix: np.ndarray with shape [num_options, num_attributes]
    """
    import numpy as np

    option_names: List[str] = []
    matrix_rows: List[List[float]] = []

    attribute_names = scenario_config.get("attribute_names", ATTRIBUTE_NAMES)
    for option in scenario_config.get("options", []):
        option_names.append(option["name"])
        profile = option["profile"]
        matrix_rows.append([float(profile[attr]) for attr in attribute_names])

    matrix = np.asarray(matrix_rows, dtype=float)
    return option_names, attribute_names, matrix
