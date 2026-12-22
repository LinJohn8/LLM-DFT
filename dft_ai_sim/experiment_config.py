"""Configuration and planning for opt-in simulation experiments."""
from __future__ import annotations

from dataclasses import fields
from itertools import product
import json
import math
from pathlib import Path
from decimal import Decimal

from .config import SCENARIO_LIBRARY, SimulationConfig
from .research_providers import LIVE_TYPES, check_context
from .runtime_archive import archive_plan
from .recovery import ROUND_BYTES, recovery_settings
from .structured_signals import output_mode


CONDITIONS = {
    "human_only": (False, False, False, "dynamic", True, None),
    "attention_only": (True, False, False, "dynamic", True, None),
    "evaluation_only": (False, True, False, "dynamic", True, None),
    "original_full_ai": (True, True, True, "dynamic", True, None),
    "strict_dual_path": (True, True, False, "dynamic", True, None),
    "decoupled_dual_path": (True, True, False, "initial", True, None),
    "uniform_dual_path": (True, True, False, "uniform", True, None),
    "strict_dual_path_feedback_off": (True, True, False, "dynamic", False, None),
    "strict_dual_path_feedback_fixed": (True, True, False, "dynamic", True, None),
    "strict_dual_path_noise_off": (True, True, False, "dynamic", True, 0.0),
    # AI attention changes each round while the first AI evaluation reference is reused.
    "dynamic_attention_fixed_evaluation": (True, True, False, "dynamic", True, None),
}

CALIBRATED_CONDITIONS = {"calibrated_attention_only", "calibrated_evaluation_only"}
E1_PAIRED = ["human_only", "uncalibrated_attention_only", "uncalibrated_evaluation_only",
             "calibrated_attention_only", "calibrated_evaluation_only"]
CONDITIONS.update({name: CONDITIONS[name.split("_", 1)[1]] for name in E1_PAIRED[1:]})
CONDITIONS["frozen_evaluation_only"] = (False, True, False, "initial", True, None)

PACKAGES = {
    "e0": ["human_only", "attention_only", "evaluation_only", "original_full_ai"],
    "e1": ["human_only", "attention_only", "evaluation_only"],
    "e2": ["human_only", "attention_only", "evaluation_only", "original_full_ai", "strict_dual_path",
           "decoupled_dual_path"] + [f"factor_{a}{e}{u}" for a, e, u in product(range(2), repeat=3)],
    "e3": ["original_full_ai"],
    "e4": [name for name in CONDITIONS if name not in E1_PAIRED[1:]],
    "e5": ["human_only", "attention_only", "evaluation_only", "strict_dual_path"],
    "e6": ["human_only", "attention_only", "evaluation_only", "original_full_ai", "strict_dual_path"],
}
BOUNDS = {
    "lambda_h": (0, 1), "beta_0": (0, 1), "gamma_h": (0, 1), "phi_h": (0, 1),
    "theta_h": (0, 10), "noise_scale": (0, 10), "decision_threshold": (0, 100),
    "alpha_h": (0, 1), "delta_h": (0, 100),
    "uncertainty_diff_weight": (0, 10), "uncertainty_conf_weight": (0, 10),
    "uncertainty_history_weight": (0, 10), "uncertainty_disagreement_weight": (0, 10),
    "uncertainty_ambiguity_weight": (0, 10),
}
PARAMETER_BOUNDS = {**BOUNDS, "confidence_override": (0, 1), "signal_noise_scale": (0, 10),
                    "ai_signal_scale": (0, 2), "target_strength": (0, 100)}


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def project_path(value):
    return PROJECT_ROOT / Path(value)


def resolve_paths(config):
    for owner, keys in ((config, ("output",)), (config.get("data", {}), ("path", "normalization_path")),
                        (config.get("experiment", {}), ("reference_manifest",)),
                        (config.get("signals", {}), ("destination",)),
                        (config.get("simulation", {}), ("stop_signal_file",))):
        for key in keys:
            if owner.get(key):
                owner[key] = str(project_path(owner[key]))
    def provider_paths(spec):
        if spec.get("provider_type") == "replay" and spec.get("path"):
            spec["path"] = str(project_path(spec["path"]))
        for model in spec.get("models", {}).values():
            provider_paths(model)
    provider_paths(config.get("provider", {}))
    return config


def load_config(path, *, models_file=None, local_models=False):
    def unique_keys(pairs):
        values = {}
        for key, value in pairs:
            if key in values:
                raise ValueError(f"Duplicate configuration key: {key}")
            values[key] = value
        return values

    path = project_path(path)
    with path.open(encoding="utf-8") as handle:
        config = json.load(handle, object_pairs_hook=unique_keys)
    provider = config.get("provider", {})
    if models_file and provider.get("provider_type") != "multi":
        raise ValueError("--models-file requires a multi-model experiment")
    if provider.get("provider_type") == "multi" and (models_file or "models_file" in provider):
        local = project_path("configs/models.local.json")
        reference = provider.get("models_file", "")
        chosen = (project_path(models_file) if models_file else local if local_models and local.is_file()
                  and Path(reference).name == "models.research.example.json" else path.parent / reference)
        with chosen.open(encoding="utf-8") as handle:
            config["provider"] = {"provider_type": "multi", **json.load(handle, object_pairs_hook=unique_keys)}
    validate_config(config)
    return resolve_paths(config) if local_models else config


def parameter_values(name, spec):
    if isinstance(spec, dict):
        if set(spec) != {"min", "max", "step"} or any(
            type(value) not in (int, float) or not math.isfinite(value) for value in spec.values()
        ):
            raise ValueError(f"Invalid parameter grid for {name}")
        start, stop, step = (Decimal(str(spec[key])) for key in ("min", "max", "step"))
        lo, hi = PARAMETER_BOUNDS[name]
        if not lo <= start <= stop <= hi or step <= 0:
            raise ValueError(f"Invalid grid bounds for {name}")
        count = (stop - start) // step + 1
        if count > 10000:
            raise ValueError(f"Grid for {name} exceeds 10000 values")
        values = [float(start + index * step) for index in range(int(count))]
        if Decimal(str(values[-1])) != stop:
            if len(values) == 10000:
                raise ValueError(f"Grid for {name} exceeds 10000 values")
            values.append(float(stop))
        return values
    return spec


def validate_config(config):
    if not isinstance(config, dict):
        raise ValueError("Configuration must be a JSON object")
    allowed = {"experiment", "data", "simulation", "sampling", "scenarios", "provider",
               "calibration", "parameters", "logging", "analysis", "output", "replicates",
               "stage", "random_seeds", "budget", "signals", "signal_request_strategy", "archiving", "recovery",
               "execution_mode"}
    unknown = set(config) - allowed
    if unknown:
        raise ValueError(f"Unknown top-level fields: {sorted(unknown)}")
    if config.get("execution_mode", "live") not in {"live", "signal_bank_replay"}:
        raise ValueError("execution_mode must be live or signal_bank_replay")
    experiment = config.get("experiment", {})
    if not isinstance(experiment, dict) or set(experiment) - {
        "id", "conditions", "model_label", "reference_manifest", "protocol"
    }:
        raise ValueError("Invalid experiment configuration fields")
    package = experiment.get("id")
    if package not in PACKAGES:
        raise ValueError("experiment.id must be e0 through e6")
    if config.get("stage", "development") not in {"development", "pilot", "research"}:
        raise ValueError("Invalid stage")
    seeds = config.get("random_seeds", [config.get("simulation", {}).get("random_seed", 42)])
    if (not isinstance(seeds, list) or not seeds or any(type(seed) is not int for seed in seeds)
            or len(set(seeds)) != len(seeds)):
        raise ValueError("random_seeds must contain unique integers")
    from .token_budget import validate_budget
    validate_budget(config.get("budget", {}))
    archive_plan(config, 0, 0)
    recovery_settings(config)
    signals = config.get("signals", {})
    if not isinstance(signals, dict) or set(signals) - {"protocol", "destination"}:
        raise ValueError("Invalid signals settings")
    if signals:
        from .signal_bank import PROTOCOLS
        if signals.get("protocol", "fixed_temporal_sequence") not in PROTOCOLS:
            raise ValueError("Invalid signals.protocol")
    if config.get("signal_request_strategy", "legacy_all_signals") not in {
            "legacy_all_signals", "required_signals_only", "shared_reference"}:
        raise ValueError("Unknown signal request strategy")
    conditions = experiment.get("conditions", PACKAGES[package])
    if not isinstance(conditions, list) or not conditions or len(set(conditions)) != len(conditions):
        raise ValueError("conditions must be a nonempty list of unique names")
    for condition in conditions:
        if condition not in CONDITIONS and condition not in {
            f"factor_{a}{e}{u}" for a, e, u in product(range(2), repeat=3)
        }:
            raise ValueError(f"Unknown condition: {condition}")
    simulation = config.get("simulation", {})
    valid_simulation = {item.name for item in fields(SimulationConfig)} - {
        "deepseek_api_key", "minimax_openai_api_key", "minimax_anthropic_api_key",
        "use_ai_attention", "use_ai_evaluation", "use_ai_uncertainty", "coupling_mode",
    }
    if set(simulation) - valid_simulation:
        raise ValueError(f"Unknown or forbidden simulation fields: {sorted(set(simulation) - valid_simulation)}")
    if type(simulation.get("max_rounds", 25)) is not int or simulation.get("max_rounds", 25) < 1:
        raise ValueError("max_rounds must be a positive integer")
    if simulation.get("feedback_mode", "engineering") not in {"engineering", "paper"}:
        raise ValueError("Invalid feedback mode")
    if simulation.get("uncertainty_mode", "legacy") not in {"legacy", "paper_aligned"}:
        raise ValueError("Invalid uncertainty mode")
    provider = config.get("provider", {})
    parameters = config.get("parameters", {})
    if not isinstance(parameters, dict) or set(parameters) - set(PARAMETER_BOUNDS):
        raise ValueError("Unknown parameter scan field")
    entries = [(name, [value]) for name, value in simulation.items() if name in BOUNDS]
    entries += [(name, parameter_values(name, spec)) for name, spec in parameters.items()]
    for name, values in entries:
        lo, hi = PARAMETER_BOUNDS[name]
        if name == "confidence_override" and provider.get("provider_type") not in {"mock", "replay"}:
            raise ValueError("confidence_override scans require mock or replay signals")
        if not isinstance(values, list) or not values or any(
            isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value)
            or not lo <= value <= hi for value in values
        ):
            raise ValueError(f"Invalid values for {name}")
        if len(set(values)) != len(values):
            raise ValueError(f"Duplicate values for {name}")
    scenarios = config.get("scenarios", ["wellbeing_default"])
    if not isinstance(scenarios, list) or not scenarios:
        raise ValueError("scenarios must be a nonempty list")
    from .scenarios import resolve_scenario
    resolved = [resolve_scenario(spec, simulation.get("random_seed", 42)) for spec in scenarios]
    scenario_ids = [name for name, _ in resolved]
    if len(set(scenario_ids)) != len(scenario_ids):
        raise ValueError("Duplicate scenarios")
    if provider.get("provider_type") == "multi":
        models = provider.get("models")
        if package != "e6" or not isinstance(models, dict) or not models:
            raise ValueError("Multi-model provider requires e6 and a nonempty models mapping")
        for name, model in models.items():
            if (not isinstance(name, str) or not name or not isinstance(model, dict)
                    or type(model.get("enabled", True)) is not bool):
                raise ValueError("Invalid multi-model configuration")
            if model.get("enabled", True):
                validate_config({**config, "provider": {k: v for k, v in model.items() if k != "enabled"}})
        enabled_models = [model for model in models.values() if model.get("enabled", True)]
        provider = {key: value for key, value in
                    (enabled_models[0] if enabled_models else next(iter(models.values()))).items()
                    if key != "enabled"}
    if provider.get("provider_type") not in {"rule", "mock", "replay", *LIVE_TYPES}:
        raise ValueError("Invalid or missing provider_type")
    allowed_provider_fields = {"provider_type", "path", "signal_source_id", "signal_trace_id",
                               "attention", "evaluation", "confidence", "model_id", "base_url",
                               "api_key_env", "timeout", "max_retries", "temperature", "confidence_override",
                               "generation_mode", "top_p", "max_tokens", "seed",
                               "requests_per_minute", "concurrency"}
    live_fields = {"provider_type", "model_id", "base_url", "api_key_env", "timeout", "max_retries",
                   "temperature", "generation_mode", "top_p", "max_tokens", "seed", "context_mode", "state_source",
                   "requests_per_minute", "concurrency", "capabilities", "reasoning_effort", "thinking",
                   "allow_local_state", "model_label", "model_family", "model_version", "deployment_mode",
                   "structured_output_mode", "reasoning_settings", "max_concurrency", "token_budget",
                   "unsupported_parameter_policy", "numeric_policy", "format_retries", "output_limit_field"}
    replay_identity = {"expected_model_id", "expected_model_version", "expected_prompt_version",
                       "expected_generation_mode", "expected_generation_settings_hash", "expected_bank_sha256"}
    allowed_provider_fields |= live_fields | replay_identity
    if set(provider) - allowed_provider_fields:
        raise ValueError("Unknown provider fields; credentials must be supplied through environment variables")
    per_type = {
        "rule": {"provider_type"},
        "mock": {"provider_type", "attention", "evaluation", "confidence", "confidence_override"},
        "replay": {"provider_type", "path", "signal_source_id", "signal_trace_id", "confidence_override"} | replay_identity,
        "openai_compatible": {"provider_type", "model_id", "base_url", "api_key_env", "timeout",
                              "max_retries", "temperature", "generation_mode", "top_p", "max_tokens", "seed",
                              "context_mode", "requests_per_minute", "concurrency"},
        "deepseek": {"provider_type", "model_id", "base_url", "api_key_env", "context_mode",
                     "requests_per_minute", "concurrency"},
        "minimax_openai": {"provider_type", "model_id", "base_url", "api_key_env", "context_mode",
                           "requests_per_minute", "concurrency"},
        "minimax_anthropic": {"provider_type", "model_id", "base_url", "api_key_env", "context_mode",
                              "requests_per_minute", "concurrency"},
    }
    per_type.update(dict.fromkeys(LIVE_TYPES, live_fields))
    unsupported = set(provider) - per_type[provider["provider_type"]]
    if unsupported:
        raise ValueError(f"Unsupported provider options: {sorted(unsupported)}")
    if "confidence_override" in provider and (provider["provider_type"] not in {"mock", "replay"}
            or not isinstance(provider["confidence_override"], (int, float))
            or not 0 <= provider["confidence_override"] <= 1):
        raise ValueError("Confidence override requires mock or replay and a value in [0, 1]")
    if provider.get("provider_type") == "replay" and not all(provider.get(k) for k in
            ("path", "signal_source_id", "signal_trace_id")):
        raise ValueError("Replay requires path, signal_source_id and signal_trace_id")
    if provider.get("provider_type") == "mock":
        from .research_providers import AISignal
        try:
            signal = AISignal(provider["attention"], provider["evaluation"], provider["confidence"])
            for _, scenario in resolved:
                signal.validate(len(scenario["options"]), len(scenario["attribute_names"]))
        except KeyError as exc:
            raise ValueError(f"Missing mock signal field: {exc}") from exc
    if provider.get("provider_type") in LIVE_TYPES:
        required = {"model_id", "base_url"}
        if provider.get("deployment_mode") != "local":
            required.add("api_key_env")
        if not all(isinstance(provider.get(key), str) and provider[key].strip() for key in required):
            raise ValueError("Live provider requires explicit model_id, base_url and api_key_env")
        if provider.get("deployment_mode", "cloud") not in {"cloud", "local"}:
            raise ValueError("Invalid Live deployment_mode")
        if provider.get("unsupported_parameter_policy", "omit") not in {"omit", "reject"} or provider.get("numeric_policy", "strict") not in {"strict", "clip_normalize"}:
            raise ValueError("Invalid request parameter or numeric policy")
        if type(provider.get("format_retries", 0)) is not int or provider.get("format_retries", 0) < 0:
            raise ValueError("format_retries must be a nonnegative integer")
        if provider.get("output_limit_field", "max_tokens") not in {"max_tokens", "max_completion_tokens"} or (
                provider.get("output_limit_field") == "max_completion_tokens" and provider["provider_type"] in {"anthropic_compatible", "minimax_anthropic"}):
            raise ValueError("Unsupported output_limit_field")
        if not isinstance(provider.get("reasoning_settings", {}), dict) or set(provider.get("reasoning_settings", {})) - {"reasoning_effort", "thinking"}:
            raise ValueError("Invalid reasoning_settings")
        validate_budget(provider.get("token_budget", {}))
        if set(provider.get("token_budget", {})) & {"max_global_tokens", "max_global_requests"}:
            raise ValueError("Configure global budgets at the experiment level")
        if provider.get("context_mode", "task_only") not in {
                "task_only", "synthetic_state", "synthetic_closed_loop", "local_closed_loop"}:
            raise ValueError("Invalid live provider context_mode")
        if type(provider.get("allow_local_state", False)) is not bool:
            raise ValueError("allow_local_state must be boolean")
        capabilities = provider.get("capabilities", {})
        if (not isinstance(capabilities, dict) or set(capabilities) - {
                "response_format", "temperature", "top_p", "max_tokens", "seed", "reasoning_effort",
                *{"supports_" + name for name in ("json_object", "json_schema", "strict_schema", "schema_constraints",
                    "temperature", "top_p", "max_tokens", "seed", "reasoning_effort", "usage_reporting",
                    "cached_token_reporting", "local_grammar", "thinking")}}
                or any(type(value) is not bool for value in capabilities.values())):
            raise ValueError("Invalid capabilities")
        output_mode(provider)
        if any(type(provider.get(key, 1)) is not int or not 1 <= provider.get(key, 1) <= 20
               for key in ("concurrency", "max_concurrency")):
            raise ValueError("Provider concurrency must be an integer from 1 to 20")
        rpm = provider.get("requests_per_minute")
        if rpm is not None and (isinstance(rpm, bool) or not isinstance(rpm, (int, float))
                                or not math.isfinite(rpm) or rpm <= 0):
            raise ValueError("requests_per_minute must be positive")
    simulation_rpm = simulation.get("llm_requests_per_minute")
    if simulation_rpm is not None and (isinstance(simulation_rpm, bool)
        or not isinstance(simulation_rpm, (int, float)) or not math.isfinite(simulation_rpm)
        or simulation_rpm <= 0):
        raise ValueError("llm_requests_per_minute must be positive")
    if provider.get("provider_type") in LIVE_TYPES:
        if (not isinstance(provider.get("timeout", 60), (int, float)) or provider.get("timeout", 60) <= 0
                or type(provider.get("max_retries", 2)) is not int or provider.get("max_retries", 2) < 0
                or not isinstance(provider.get("temperature", .2), (int, float))
                or not 0 <= provider.get("temperature", .2) <= 2):
            raise ValueError("Invalid live provider timeout, retries or temperature")
        if provider.get("generation_mode", "unified_call") not in {"unified_call", "split_calls"}:
            raise ValueError("Invalid generation mode")
        if ("top_p" in provider and (not isinstance(provider["top_p"], (int, float))
                                     or not 0 <= provider["top_p"] <= 1)):
            raise ValueError("top_p must be in [0, 1]")
        if "max_tokens" in provider and (type(provider["max_tokens"]) is not int or provider["max_tokens"] < 1):
            raise ValueError("max_tokens must be a positive integer")
        if "seed" in provider and type(provider["seed"]) is not int:
            raise ValueError("seed must be an integer")
    data = config.get("data", {})
    if not isinstance(data, dict) or set(data) - {"path", "mode", "normalization_path", "subject_ids", "synthetic", "duplicate_row_ids"}:
        raise ValueError("Invalid data configuration fields")
    if not data.get("path") or data.get("mode", "corrected") not in {"legacy", "corrected"}:
        raise ValueError("data.path and a valid preprocessing mode are required")
    if data.get("duplicate_row_ids", "reject") not in {"reject", "source_order"} or (
            "duplicate_row_ids" in data and data.get("mode", "corrected") != "corrected"):
        raise ValueError("duplicate_row_ids requires corrected preprocessing and reject or source_order")
    if data.get("normalization_path") and data.get("mode", "corrected") != "corrected":
        raise ValueError("Reference normalization requires corrected preprocessing")
    if type(data.get("synthetic", False)) is not bool:
        raise ValueError("data.synthetic must be boolean")
    if provider.get("provider_type") in LIVE_TYPES:
        check_context(provider, "synthetic" if data.get("synthetic") else "questionnaire")
    if config.get("signal_request_strategy") == "shared_reference" and provider["provider_type"] != "replay":
        raise ValueError("shared_reference requires Replay")
    if config.get("signal_request_strategy") == "required_signals_only" and (
            package in {"e1", "e2", "e3", "e4"} or config.get("calibration", {}).get("enabled")):
        raise ValueError("This experiment requires a shared AI reference")
    if "subject_ids" in data and (not isinstance(data["subject_ids"], list) or not data["subject_ids"]
                                  or len(set(data["subject_ids"])) != len(data["subject_ids"])):
        raise ValueError("subject_ids must be a nonempty list of unique identifiers")
    if type(simulation.get("random_seed", 42)) is not int:
        raise ValueError("random_seed must be an integer")
    for key in ("sampling_batch_id", "replicate_id"):
        if type(simulation.get(key, 0)) is not int or simulation.get(key, 0) < 0:
            raise ValueError(f"{key} must be a nonnegative integer")
    if type(simulation.get("signal_noise_enabled", False)) is not bool:
        raise ValueError("signal_noise_enabled must be boolean")
    if simulation.get("signal_noise_distribution", "gaussian") != "gaussian":
        raise ValueError("Unsupported signal_noise_distribution")
    scale = simulation.get("signal_noise_scale", 0.0)
    if not isinstance(scale, (int, float)) or not math.isfinite(scale) or scale < 0:
        raise ValueError("signal_noise_scale must be finite and nonnegative")
    signal_scale = simulation.get("ai_signal_scale", 1.0)
    if (isinstance(signal_scale, bool) or not isinstance(signal_scale, (int, float))
            or not math.isfinite(signal_scale) or not 0 <= signal_scale <= 2):
        raise ValueError("ai_signal_scale must be in [0, 2]")
    sampling = config.get("sampling", {})
    if not isinstance(sampling, dict) or set(sampling) - {"mode", "size", "batches", "strata"}:
        raise ValueError("Unknown sampling configuration field")
    if sampling.get("mode", "fixed") not in {"fixed", "random", "stratified"}:
        raise ValueError("Invalid sampling mode")
    for name, value in (("batches", sampling.get("batches", 1)), ("replicates", config.get("replicates", 1))):
        if type(value) is not int or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    if sampling.get("mode", "fixed") == "fixed" and sampling.get("batches", 1) != 1:
        raise ValueError("Fixed sampling supports a single batch")
    if sampling.get("size") is not None and (type(sampling["size"]) is not int or sampling["size"] < 1):
        raise ValueError("sampling.size must be a positive integer")
    calibration = config.get("calibration", {})
    if not isinstance(calibration, dict) or set(calibration) - {
        "enabled", "mode", "scope", "target", "fixed_attention", "fixed_evaluation",
        "lambda_bounds", "beta_bounds", "absolute_tolerance", "relative_tolerance",
        "grid_size", "unmatched_policy", "budget_rounds"
    }:
        raise ValueError("Unknown calibration configuration field")
    if type(calibration.get("enabled", False)) is not bool:
        raise ValueError("calibration.enabled must be boolean")
    if set(conditions) & CALIBRATED_CONDITIONS and not calibration.get("enabled"):
        raise ValueError("Calibrated conditions require enabled calibration")
    if "target_strength" in parameters and (
        not calibration.get("enabled") or "target" in calibration
        or any(value <= 0 for value in parameter_values("target_strength", parameters["target_strength"]))
    ):
        raise ValueError("target_strength scans require enabled calibration without a fixed target")
    if "signal_noise_scale" in parameters and not simulation.get("signal_noise_enabled", False):
        raise ValueError("signal_noise_scale scans require signal_noise_enabled")
    if calibration.get("enabled", False):
        if provider["provider_type"] not in {"mock", "replay"}:
            raise ValueError("Calibration requires fixed mock or replay signals")
        if calibration.get("scope", "per_subject") not in {"per_subject", "cohort"}:
            raise ValueError("Invalid calibration scope")
        targets = [calibration.get(k) for k in ("target", "fixed_attention", "fixed_evaluation")]
        if sum(value is not None for value in targets) + ("target_strength" in parameters) != 1:
            raise ValueError("Choose exactly one calibration target or fixed parameter")
        if calibration.get("target") is not None and calibration["target"] <= 0:
            raise ValueError("Calibration target must be positive")
        mode = calibration.get("mode", "initial_valence_l2")
        if mode not in {"initial_valence_l2", "cumulative_valence_l2"}:
            raise ValueError("Unsupported calibration mode")
        if mode == "cumulative_valence_l2":
            rounds = calibration.get("budget_rounds")
            if type(rounds) is not int or not 1 <= rounds <= simulation.get("max_rounds", 25):
                raise ValueError("budget_rounds must be within the planned trajectory")
            if any(name not in {*E1_PAIRED, "attention_only", "evaluation_only"} for name in conditions):
                raise ValueError("Cumulative matching is defined between single-path interventions")
        elif "budget_rounds" in calibration:
            raise ValueError("budget_rounds requires cumulative_valence_l2")
        if calibration.get("unmatched_policy", "mark_invalid") != "mark_invalid":
            raise ValueError("Unsupported unmatched calibration policy")
        for name in ("lambda_bounds", "beta_bounds"):
            bounds = calibration.get(name, [0., 1.])
            if (not isinstance(bounds, list) or len(bounds) != 2
                    or any(not isinstance(value, (int, float)) or not math.isfinite(value) for value in bounds)
                    or not 0 <= bounds[0] < bounds[1] <= 1):
                raise ValueError(f"Invalid {name}")
        for name, default in (("absolute_tolerance", 1e-6), ("relative_tolerance", .01)):
            value = calibration.get(name, default)
            if not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                raise ValueError(f"Invalid {name}")
        if type(calibration.get("grid_size", 33)) is not int or calibration.get("grid_size", 33) < 3:
            raise ValueError("grid_size must be at least 3")
        for name, bounds_name in (("fixed_attention", "lambda_bounds"), ("fixed_evaluation", "beta_bounds")):
            value = calibration.get(name)
            bounds = calibration.get(bounds_name, [0., 1.])
            if value is not None and (not isinstance(value, (int, float)) or not bounds[0] <= value <= bounds[1]):
                raise ValueError(f"Invalid {name}")
    if not isinstance(config.get("output", "outputs/research"), str):
        raise ValueError("output must be a path string")
    analysis = config.get("analysis", {})
    if not isinstance(analysis, dict) or set(analysis) - {
        "equivalence_margin", "rounds_equivalence_margin", "bootstrap_samples", "comparison_round", "include_extensions"
    }:
        raise ValueError("Invalid analysis configuration fields")
    if "equivalence_margin" in analysis and (
        not isinstance(analysis["equivalence_margin"], (int, float))
        or not math.isfinite(analysis["equivalence_margin"]) or analysis["equivalence_margin"] < 0
    ):
        raise ValueError("analysis.equivalence_margin must be nonnegative")
    if "rounds_equivalence_margin" in analysis and (
        type(analysis["rounds_equivalence_margin"]) not in (int, float)
        or not math.isfinite(analysis["rounds_equivalence_margin"]) or analysis["rounds_equivalence_margin"] < 0
    ):
        raise ValueError("analysis.rounds_equivalence_margin must be nonnegative")
    if type(analysis.get("bootstrap_samples", 1000)) is not int or analysis.get("bootstrap_samples", 1000) < 1:
        raise ValueError("analysis.bootstrap_samples must be positive")
    if "comparison_round" in analysis and (
        type(analysis["comparison_round"]) is not int
        or not 1 <= analysis["comparison_round"] <= simulation.get("max_rounds", 25)
    ):
        raise ValueError("analysis.comparison_round must be within the planned trajectory")
    if type(analysis.get("include_extensions", False)) is not bool:
        raise ValueError("analysis.include_extensions must be boolean")
    return config


def condition_settings(name):
    if name.startswith("factor_"):
        flags = name.removeprefix("factor_")
        return tuple(flag == "1" for flag in flags) + ("dynamic", True, None)
    return CONDITIONS[name]


def make_plan(config):
    validate_config(config)
    if "random_seeds" in config:
        plans = [make_plan({**{k: v for k, v in config.items() if k != "random_seeds"},
                            "simulation": {**config.get("simulation", {}), "random_seed": seed}})
                 for seed in config["random_seeds"]]
        result = {**plans[0], "random_seeds": config["random_seeds"], "seed_plans": plans}
        for key in ("estimated_trajectories", "max_simulation_rounds", "estimated_request_upper_bound"):
            result[key] = sum(plan[key] for plan in plans)
        result["token_budget"] = merge_budgets([plan["token_budget"] for plan in plans])
        result["archiving"] = archive_plan(config, result["max_simulation_rounds"], result["estimated_request_upper_bound"])
        if "models" in result:
            result["token_budget"]["by_model"] = {name: merge_budgets([plan["token_budget"]["by_model"][name]
                for plan in plans]) for name in result["models"]}
            result["models"] = {name: {**item, **{key: sum(plan["models"][name][key] for plan in plans)
                for key in ("estimated_trajectories", "estimated_request_upper_bound")}}
                for name, item in result["models"].items()}
        return result
    if config["provider"]["provider_type"] == "multi":
        models = {name: {k: v for k, v in spec.items() if k != "enabled"}
                  for name, spec in config["provider"]["models"].items() if spec.get("enabled", True)}
        if not models:
            raise ValueError("Select at least one enabled model for E6")
        plans = {name: make_plan({**config, "provider": spec}) for name, spec in models.items()}
        first = next(iter(plans.values())).copy()
        first["provider"] = "multi"
        first["requires_live"] = any(item["requires_live"] for item in plans.values())
        first["models"] = {name: {"provider": item["provider"],
                                   "estimated_trajectories": item["estimated_trajectories"],
                                   "estimated_request_upper_bound": item["estimated_request_upper_bound"]}
                           for name, item in plans.items()}
        for key in ("estimated_trajectories", "max_simulation_rounds", "estimated_request_upper_bound"):
            first[key] = sum(item[key] for item in plans.values())
        first["token_budget"] = merge_budgets([item["token_budget"] for item in plans.values()])
        first["token_budget"]["by_model"] = {name: item["token_budget"] for name, item in plans.items()}
        first["model_protocols"] = {name: item["model_protocols"] for name, item in plans.items()}
        first["archiving"] = archive_plan(config, first["max_simulation_rounds"], first["estimated_request_upper_bound"])
        return first
    names = sorted(config.get("parameters", {}))
    combinations = [dict(zip(names, values)) for values in
                    product(*(parameter_values(name, config["parameters"][name]) for name in names))]
    if not combinations:
        combinations = [{}]
    data_path = Path(config["data"]["path"])
    if not data_path.is_file():
        raise FileNotFoundError(f"Input data not found: {data_path}")
    reference_manifest = config["experiment"].get("reference_manifest")
    if reference_manifest and not Path(reference_manifest).is_file():
        raise FileNotFoundError(f"Historical reference manifest not found: {reference_manifest}")
    # CSV row count is used only for planning. No preprocessing or simulation runs here.
    import pandas as pd
    columns = pd.read_csv(data_path, nrows=0).columns
    if len(columns) == 0:
        raise ValueError("Input CSV has no columns")
    ids = config["data"].get("subject_ids")
    if ids is not None:
        if "subject_id" in columns:
            input_ids = pd.read_csv(data_path, usecols=["subject_id"], dtype="string")["subject_id"]
        elif config["data"].get("mode", "corrected") == "corrected":
            from .research_data import research_subject_ids
            source = pd.read_csv(data_path)
            source.columns = source.columns.str.strip()
            input_ids, _ = research_subject_ids(source, config["data"].get("duplicate_row_ids", "reject"))
        else:
            raise ValueError("Selecting legacy subject IDs requires an input subject_id column")
        available = set(input_ids.dropna().astype(str))
        if not set(ids).issubset(available):
            raise ValueError("Selected subject ID not present in input")
        subjects = int(input_ids.isin(ids).sum())
    else:
        subjects = len(pd.read_csv(data_path, usecols=[columns[0]]))
    size = config.get("sampling", {}).get("size") or subjects
    if size > subjects or subjects == 0:
        raise ValueError("Invalid sample size for input data")
    conditions = config["experiment"].get("conditions", PACKAGES[config["experiment"]["id"]])
    batches = config.get("sampling", {}).get("batches", 1)
    replicates = config.get("replicates", 1)
    count = len(combinations) * len(conditions) * len(config.get("scenarios", ["wellbeing_default"])) * size * batches * replicates
    rounds = config.get("simulation", {}).get("max_rounds", 25)
    total_rounds = count * rounds
    live = config["provider"]["provider_type"] in LIVE_TYPES
    from .token_budget import estimate_budget
    token_count = count
    if config.get("signal_request_strategy") == "required_signals_only":
        token_count = count // len(conditions) * sum(any(condition_settings(name)[:3]) for name in conditions)
    budget = estimate_budget({"estimated_trajectories": token_count, "max_rounds_per_trajectory": rounds},
                             config["provider"], {**config.get("budget", {}), **config["provider"].get("token_budget", {})})
    return {"experiment": config["experiment"]["id"], "conditions": conditions, "parameter_combinations": combinations,
            "execution_mode": config.get("execution_mode", "signal_bank_replay" if config["provider"]["provider_type"] == "replay" else "live"),
            "stage": config.get("stage", "development"), "protocol": config["experiment"].get("protocol"),
            "random_seed": config.get("simulation", {}).get("random_seed", 42),
            "subject_count": subjects, "sample_size": size, "batches": batches, "replicates": replicates,
            "scenarios": [item if isinstance(item, str) else item["id"] for item in config.get("scenarios", ["wellbeing_default"])], "estimated_trajectories": count,
            "max_rounds_per_trajectory": rounds, "max_simulation_rounds": total_rounds,
            "estimated_request_upper_bound": budget["maximum_planned_requests"], "token_budget": budget,
            "requires_live": live,
            "model_protocols": {**{key: config["provider"].get(key) for key in
                ("model_id", "model_label", "model_family", "provider_type", "token_budget")},
                "context_mode": config["provider"].get("context_mode", "task_only") if live else config["provider"]["provider_type"],
                "deployment_mode": config["provider"].get("deployment_mode", "cloud") if live else config["provider"]["provider_type"],
                "generation_mode": config["provider"].get("generation_mode", "unified_call") if live else None,
                "structured_output_mode": output_mode(config["provider"]) if live else None},
            "configured_budget": config.get("budget", {}),
            "archiving": archive_plan(config, total_rounds, budget["maximum_planned_requests"]),
            "recovery": {**recovery_settings(config), "estimated_storage_bytes": rounds * ROUND_BYTES,
                         "storage_basis": "One active trajectory at a time, before filesystem overhead"},
            "provider": config["provider"]["provider_type"], "input_path": str(data_path),
            "historical_reference_manifest": reference_manifest,
            "historical_reproduction_gaps": (["historical configuration", "historical random seed",
                "historical AI signal trace", "historical result artifacts", "historical task matrix",
                "historical preprocessing and stopping rule"]
                if config["experiment"]["id"] == "e0" and not reference_manifest else []),
            "output_path": config.get("output", "outputs/research"),
            "resource_warning": ("Plan contains a large workload"
                                if count > 10000 or total_rounds > 100000 else None)}


def merge_budgets(budgets):
    fields = ("expected_trajectories", "maximum_iterations", "expected_iterations", "estimated_requests",
              "maximum_planned_requests", "estimated_input_tokens", "estimated_output_tokens",
              "estimated_total_tokens", "maximum_planned_token_estimate")
    return {**{name: sum(budget[name] for budget in budgets) for name in fields},
            "upper_estimate_basis": "Configured assumptions; actual usage may differ",
            "estimated_cost": sum(item["estimated_cost"] for item in budgets)
                if all(item.get("estimated_cost") is not None for item in budgets) else None}


def validate_historical_reference(reference, config, inputs):
    from .research_data import digest
    fields = {"data_sha256", "replay_sha256", "preprocessing", "scenarios", "simulation", "sampling",
              "signal_source_id", "signal_trace_id", "results"}
    if not isinstance(reference, dict) or not fields <= reference.keys():
        raise ValueError("Historical reference must specify data, Replay, scenarios, preprocessing, simulation and results")
    provider = config["provider"]
    expected = {"data_sha256": inputs["data"], "replay_sha256": inputs.get("replay"),
                "preprocessing": config["data"].get("mode", "corrected"),
                "scenarios": config.get("scenarios", ["wellbeing_default"]), "simulation": config.get("simulation", {}),
                "sampling": config.get("sampling", {}), "signal_source_id": provider.get("signal_source_id"),
                "signal_trace_id": provider.get("signal_trace_id")}
    if provider["provider_type"] != "replay" or any(digest(reference[key]) != digest(value) for key, value in expected.items()):
        raise ValueError("Historical configuration or input hashes differ from the reference manifest")
    if not reference["results"] or "random_seed" not in expected["simulation"] or "max_rounds" not in expected["simulation"]:
        raise ValueError("Historical reference requires results and explicit seed and stopping horizon")
