"""Run explicitly authorized trajectories using the existing DFT simulation."""
from __future__ import annotations

from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import platform
import tempfile

import numpy as np
import pandas as pd

from .config import SCENARIO_LIBRARY, SimulationConfig
from .dynamics import build_comparison_matrix
from .experiment_config import LIVE_TYPES, condition_settings, make_plan
from .interventions import InterventionInput, calibrate, initial_perturbations
from .mapping import (build_initial_attention, build_initial_evaluation, build_initial_preference,
                      build_initial_uncertainty, map_row_to_attribute_profile)
from .mechanical_baseline import evaluation_metrics, fixed_reference_solution, replay_evaluation
from .research_data import canonical, digest, preprocess_for_research, random_stream, sample_batches
from .research_providers import SignalProviderError, create_provider
from .output_schema import validate_artifact, validate_manifest
from .simulation import compute_prior_certainty_score, run_single_subject_simulation
from .scenarios import conflict_metrics, resolve_scenario


def file_hash(path):
    hasher = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            hasher.update(block)
    return hasher.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = canonical(value)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
        try:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _calibration_inputs(row, scenario, config, provider, rounds):
    profile = map_row_to_attribute_profile(row, config=config)
    w0 = build_initial_attention(profile)
    m0 = build_initial_evaluation(profile, scenario)
    state = {"subject_id": str(row["subject_id"]), "attribute_profile": profile, "W0_h": w0, "W_t_h": w0,
             "M_t_h": m0, "P_t_h": build_initial_preference(profile, scenario),
             "U_t_h": build_initial_uncertainty(profile, scenario), "ai_history": []}
    signals = [provider.generate_ai_signals(state, index) for index in range(1, rounds + 1)]
    first = signals[0]
    return (InterventionInput(w0, m0, first["A_t_ai"], first["M_t_ai"], first["Q_t_ai"],
                              build_comparison_matrix(m0.shape[0])), signals)


def _calibrate_rows(rows, scenario, params, provider, settings):
    window = settings.get("budget_rounds", 1)
    cases, traces = zip(*[_calibration_inputs(row, scenario, params, provider, window) for row in rows])
    options = {name: settings[name] for name in (
        "target", "fixed_attention", "fixed_evaluation", "lambda_bounds", "beta_bounds",
        "absolute_tolerance", "relative_tolerance", "grid_size"
    ) if name in settings}
    if settings.get("mode") == "cumulative_valence_l2":
        options["sequences"] = traces
    result = calibrate(cases, params, **options)
    result["initial_before_mean_l2"] = np.mean([
        [perturbation["attention_l2"], perturbation["evaluation_l2"]]
        for perturbation in (initial_perturbations(case, params) for case in cases)
    ], axis=0)
    matched_params = replace(params, lambda_h=result["lambda_h"], beta_0=result["beta_0"])
    result["initial_after_mean_l2"] = np.mean([
        [perturbation["attention_l2"], perturbation["evaluation_l2"]]
        for perturbation in (initial_perturbations(case, matched_params) for case in cases)
    ], axis=0)
    return result


def _provider(config, scenario_name, scenario, simulation, allow_live):
    spec = dict(config["provider"])
    if spec["provider_type"] == "replay":
        spec["scenario_id"] = scenario_name
    return create_provider(spec, scenario, simulation, allow_live=allow_live)


def _mechanical(trajectory, simulation):
    if not trajectory:
        return []
    initial = np.asarray(trajectory[0]["M0_h"])
    fixed_w = np.asarray(trajectory[0]["W0_h"])
    first_reference = np.asarray(trajectory[0]["M_t_ai"])
    dynamic_weights = [step["W_for_evaluation"] for step in trajectory]
    references = [step["M_t_ai"] for step in trajectory]
    b1 = list(replay_evaluation(initial, [fixed_w] * len(trajectory), [first_reference] * len(trajectory), simulation))
    b2 = list(replay_evaluation(initial, dynamic_weights, references, simulation))
    output = []
    for index, step in enumerate(trajectory):
        matrices = {"b0": initial, "b1": b1[index], "b2": b2[index], "b3": step["M_t_h"]}
        analytic = fixed_reference_solution(initial, first_reference, fixed_w, simulation.beta_0, index + 1)
        output.append({"round_t": step["round_t"], "counterfactual_extension": step.get(
                           "counterfactual_extension", False), "stop_reason": step.get("stop_reason"),
                       **matrices, "b1_analytic": analytic,
                       "b1_analytic_error_l2": float(np.linalg.norm(b1[index] - analytic)),
                       "b2_matches_b3": bool(np.allclose(b2[index], step["M_t_h"])),
                       **{f"metrics_{name}": evaluation_metrics(
                           initial, matrix, step["M_t_ai"], fixed_w,
                           choice=step["option_names"].index(step["winner_option"]) if name == "b3" else None,
                       ) for name, matrix in matrices.items()}})
    return output


def run_experiment(config, *, execute=False, allow_live=False, resume=False):
    plan = make_plan(config)
    if not execute:
        raise PermissionError("Execution requires --execute")
    if plan["provider"] == "multi":
        models = {name: {k: v for k, v in spec.items() if k != "enabled"}
                  for name, spec in config["provider"]["models"].items() if spec.get("enabled", True)}
        if not models:
            raise ValueError("Select at least one enabled model for E6")
        if not allow_live and any(spec["provider_type"] in LIVE_TYPES for spec in models.values()):
            raise PermissionError("Live requests require --allow-live")
        results = {}
        for name, spec in models.items():
            model_output = Path(config.get("output", "outputs/research")) / digest(name)[:16]
            model_config = {**config, "provider": spec, "output": str(model_output),
                            "experiment": {**config["experiment"], "model_label": name}}
            results[name] = run_experiment(model_config, execute=True, allow_live=allow_live, resume=resume)
        return {"models": results, "completed": sum(r["completed"] for r in results.values()),
                "failed": sum(r["failed"] for r in results.values()),
                "cancelled": sum(r.get("cancelled", 0) for r in results.values()),
                "skipped": sum(r["skipped"] for r in results.values())}
    if plan["provider"] in LIVE_TYPES and not allow_live:
        raise PermissionError("Live requests require --allow-live")
    output = Path(plan["output_path"])
    input_hash = file_hash(plan["input_path"])
    inputs = {"data": input_hash}
    if plan["provider"] == "replay":
        inputs["replay"] = file_hash(config["provider"]["path"])
    reference_path = config["data"].get("normalization_path")
    if reference_path:
        inputs["normalization"] = file_hash(reference_path)
    history_path = config["experiment"].get("reference_manifest")
    if history_path:
        inputs["historical_reference"] = file_hash(history_path)
    identity = digest({"configuration": config, "inputs": inputs})
    manifest_path = output / "manifest.json"
    if manifest_path.exists():
        previous = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not resume:
            raise FileExistsError("Output already exists. Use --resume for the same configuration")
        if previous["configuration_hash"] != identity:
            raise ValueError("Cannot resume with changed configuration or input data")
    elif resume:
        raise FileNotFoundError("Cannot resume without a manifest")
    mode = config["data"].get("mode", "corrected")
    raw = pd.read_csv(plan["input_path"], dtype={"subject_id": "string"} if mode == "corrected" else None)
    reference = None
    if reference_path:
        reference = json.loads(Path(reference_path).read_text(encoding="utf-8"))
        reference = reference.get("normalization", reference)
    data, data_audit = preprocess_for_research(raw, mode, source_hash=input_hash, reference=reference)
    if config["data"].get("subject_ids"):
        data = data[data["subject_id"].astype(str).isin(config["data"]["subject_ids"])].copy()
    if ("prior_group" not in data or "prior_certainty_score" not in data
            or data["prior_group"].isna().any() or data["prior_certainty_score"].isna().any()):
        prior_config = replace(SimulationConfig(), **config.get("simulation", {}))
        groups, scores = [], []
        for _, row in data.iterrows():
            profile = map_row_to_attribute_profile(row, config=prior_config)
            w0 = build_initial_attention(profile)
            u0 = build_initial_uncertainty(profile, SCENARIO_LIBRARY["wellbeing_default"])
            p0 = build_initial_preference(profile, SCENARIO_LIBRARY["wellbeing_default"])
            score, group = compute_prior_certainty_score(w0, u0, p0, prior_config)
            prior_score = row.get("prior_certainty_score")
            prior_group = row.get("prior_group")
            if pd.notna(prior_score) and (pd.isna(prior_group) or str(prior_group).strip() not in
                                           {"weak_prior", "strong_prior"}):
                group = "strong_prior" if float(prior_score) >= prior_config.prior_certainty_threshold else "weak_prior"
                score = float(prior_score)
            elif pd.notna(prior_score) and pd.notna(prior_group):
                score, group = float(prior_score), str(prior_group).strip()
            scores.append(score)
            groups.append(group)
        if "prior_certainty_score" not in data:
            data["prior_certainty_score"] = scores
        else:
            data["prior_certainty_score"] = data["prior_certainty_score"].fillna(pd.Series(scores, index=data.index))
        if "prior_group" not in data:
            data["prior_group"] = groups
        else:
            data["prior_group"] = data["prior_group"].fillna(pd.Series(groups, index=data.index))
        data_audit["derived_prior_labels"] = True
    seed = config.get("simulation", {}).get("random_seed", 42)
    sampling = config.get("sampling", {})
    batches, sampling_audit = sample_batches(data, mode=sampling.get("mode", "fixed"),
        size=sampling.get("size"), batches=sampling.get("batches", 1), seed=seed,
        strata=sampling.get("strata", "prior_group"))
    output.mkdir(parents=True, exist_ok=True)
    if not manifest_path.exists():
        historical_reference = None
        if history_path:
            historical_reference = json.loads(Path(history_path).read_text(encoding="utf-8"))
        manifest = {"configuration_hash": identity, "configuration": config,
                    "inputs": inputs, "plan": plan, "data_audit": data_audit,
                    "historical_reference": historical_reference,
                    "sampling_audit": sampling_audit, "python": platform.python_version(),
                    "numpy": np.__version__, "pandas": pd.__version__}
        validate_manifest(manifest)
        atomic_json(manifest_path, manifest)
    completed, failed, skipped, cancelled = 0, 0, 0, 0
    sim_defaults = config.get("simulation", {})
    scenario_specs = config.get("scenarios", ["wellbeing_default"])
    scenarios = dict(resolve_scenario(spec, seed) for spec in scenario_specs)
    for scenario_name in plan["scenarios"]:
        scenario = scenarios[scenario_name]
        selected = pd.concat(batches).drop_duplicates(subset=["subject_id"])
        profile_config = replace(SimulationConfig(), **config.get("simulation", {}))
        profiles = [map_row_to_attribute_profile(row, config=profile_config) for _, row in selected.iterrows()]
        weights = np.asarray([build_initial_attention(profile) for profile in profiles])
        atomic_json(output / "scenarios" / (digest(scenario_name) + ".json"),
                    {"scenario_id": scenario_name, "definition": scenario,
                     "conflict_metrics": conflict_metrics(scenario, weights)})
        for batch_index, batch in enumerate(batches):
            for replicate in range(plan["replicates"]):
                for parameters in plan["parameter_combinations"]:
                    base = replace(SimulationConfig(), **{
                        **sim_defaults, "scenario_name": scenario_name,
                        "sampling_batch_id": batch_index, "replicate_id": replicate})
                    simulation_parameters = {key: value for key, value in parameters.items()
                                             if key not in {"confidence_override", "target_strength"}}
                    base = replace(base, **simulation_parameters)
                    provider_spec = dict(config["provider"])
                    if "confidence_override" in parameters:
                        provider_spec["confidence_override"] = parameters["confidence_override"]
                    calibration_config = dict(config.get("calibration", {}))
                    if "target_strength" in parameters:
                        calibration_config["target"] = parameters["target_strength"]
                    cohort_result = None
                    cohort_error = None
                    if calibration_config.get("enabled") and calibration_config.get("scope", "per_subject") == "cohort":
                        try:
                            provider = _provider({**config, "provider": provider_spec}, scenario_name, scenario, base, allow_live)
                            cohort_result = _calibrate_rows(
                                (row for _, row in batch.iterrows()), scenario, base, provider, calibration_config)
                        except Exception as exc:
                            cohort_error = exc
                    for _, row in batch.iterrows():
                        calibration_result = cohort_result
                        setup_error = cohort_error
                        provider = None
                        if setup_error is None:
                            try:
                                provider = _provider({**config, "provider": provider_spec}, scenario_name, scenario, base, allow_live)
                                if calibration_config.get("enabled") and cohort_result is None:
                                    calibration_result = _calibrate_rows([row], scenario, base, provider, calibration_config)
                            except Exception as exc:
                                setup_error = exc
                        for condition in plan["conditions"]:
                            job = {"subject_id": str(row["subject_id"]), "scenario_id": scenario_name,
                                   "model_label": config["experiment"].get("model_label"),
                                   "sampling_batch": batch_index, "replicate_id": replicate, "condition": condition,
                                   "parameters": parameters, "signal_trace_id": "pending"}
                            provider_kind = provider_spec["provider_type"]
                            shared_schedule = provider_kind in {"mock", "replay"}
                            job["pair_basis"] = (
                                "shared_signal_schedule" if shared_schedule
                                else "shared_subject_task_randomization"
                            )
                            job["signal_schedule_id"] = digest({
                                "provider": {key: value for key, value in provider_spec.items()
                                             if key != "confidence_override"},
                                "input_hash": input_hash,
                                "scenario_id": scenario_name,
                                "subject_id": str(row["subject_id"]),
                                "sampling_batch": batch_index,
                                "replicate_id": replicate,
                                "seed": seed,
                            }) if shared_schedule else None
                            path = output / "trajectories" / (digest(job) + ".json")
                            if path.exists() and resume:
                                existing = json.loads(path.read_text(encoding="utf-8"))
                                if existing.get("status") == "success":
                                    skipped += 1
                                    continue
                            if setup_error is not None:
                                provider_details = {}
                                if isinstance(setup_error, SignalProviderError):
                                    provider_details = {"provider_error_type": setup_error.provider_error_type,
                                                        "status_code": setup_error.status_code}
                                atomic_json(path, {"job": job, "configuration_hash": identity, "status": "failure",
                                    "stop_reason": "provider_failure" if isinstance(setup_error, SignalProviderError)
                                        else "invalid_configuration", "error_type": type(setup_error).__name__,
                                    **provider_details})
                                failed += 1
                                continue
                            a, e, u, coupling, feedback_enabled, condition_noise_scale = condition_settings(condition)
                            current = replace(base, use_ai_attention=a, use_ai_evaluation=e,
                                              use_ai_uncertainty=u, coupling_mode=coupling,
                                              experiment_mode=condition if condition in {
                                                  "human_only", "attention_only", "evaluation_only"} else "full_ai",
                                              feedback_enabled=feedback_enabled,
                                              fixed_initial_feedback=condition == "strict_dual_path_feedback_fixed",
                                              noise_scale=base.noise_scale if condition_noise_scale is None
                                              else condition_noise_scale)
                            if calibration_result and calibration_result["matched"]:
                                current = replace(current, lambda_h=calibration_result["lambda_h"],
                                                  beta_0=calibration_result["beta_0"])
                            if calibration_result and not calibration_result["matched"]:
                                artifact = {"job": job, "status": "calibration_unmatched",
                                            "calibration": calibration_result}
                                validate_artifact(artifact)
                                atomic_json(path, artifact)
                                failed += 1
                                continue
                            def noise(round_t, size):
                                return random_stream(seed, "process_noise", job["subject_id"], scenario_name,
                                                     batch_index, replicate, round_t).normal(size=size)
                            try:
                                result, trajectory, signals = run_single_subject_simulation(
                                    row, scenario, current, output, provider,
                                    paired_noise=None if plan["experiment"] == "e0" else noise,
                                    round_observer=lambda state, signal: None, validate_state=True,
                                    cancel_check=lambda: Path(current.stop_signal_file).exists(),
                                    intervention_diagnostics=bool(calibration_result or config.get(
                                        "logging", {}).get("intervention_diagnostics", False)),
                                    extend_trajectory=bool(calibration_config.get("budget_rounds") or config.get(
                                        "logging", {}).get("counterfactual_extension", False)))
                                realized_trace = digest([{
                                    "A_t_ai": signal["A_t_ai"],
                                    "M_t_ai": signal["M_t_ai"],
                                    "Q_t_ai": signal.get("llm_audit", {}).get(
                                        "confidence_override", {}).get("original", signal["Q_t_ai"]),
                                } for signal in signals])
                                source_type = provider_spec["provider_type"]
                                if source_type in {"mock", "replay"}:
                                    job["signal_trace_id"] = digest({
                                        "source": {k: v for k, v in provider_spec.items() if k != "confidence_override"},
                                        "replay_digest": inputs.get("replay"),
                                    })
                                else:
                                    job["signal_trace_id"] = realized_trace
                                for step, signal in zip(trajectory, signals, strict=True):
                                    step.update({
                                        "run_id": identity[:16], "experiment_id": plan["experiment"],
                                        "model_variant": condition, "scenario_id": scenario_name,
                                        "sampling_batch": batch_index, "replicate_id": replicate,
                                        "signal_trace_id": job["signal_trace_id"],
                                        "configuration_hash": identity, "random_seed": seed,
                                        "provider_type": config["provider"]["provider_type"],
                                        "model_id": signal.get("model"),
                                        "signal_source": signal.get("mode"),
                                        "W_initial": step["W0_h"], "W_current": step["W_previous"],
                                        "W_next": step["W_t_h"], "M_current": step["M_previous"],
                                        "M_next": step["M_t_h"], "M_AI": step["M_t_ai"],
                                        "Q": step["Q_t_ai"], "A": step["A_t_ai"], "U": step["U_t_h"],
                                        "S": step["S_t_h"], "V": step["V_t_h"], "P": step["P_t_h"],
                                        "epsilon": step["epsilon_t"],
                                        "signal_hash": digest({key: signal[key] for key in ("A_t_ai", "M_t_ai", "Q_t_ai")}),
                                    })
                                result.update(stop_reason=result["decision_reason"],
                                    threshold_reached=result["decision_reason"] == "threshold_reached",
                                    first_hit_round=result["decision_round"] if result["decision_reason"] == "threshold_reached" else None,
                                    observed_rounds=sum(not step.get("counterfactual_extension", False) for step in trajectory),
                                    censored=result["decision_reason"] == "max_rounds_reached")
                                if result["decision_reason"] == "user_cancelled":
                                    atomic_json(path, {"job": job, "configuration_hash": identity,
                                                       "status": "cancelled", "stop_reason": "user_cancelled",
                                                       "result": result})
                                    cancelled += 1
                                    continue
                                mechanical = _mechanical(trajectory, current) if plan["experiment"] == "e3" else None
                                artifact = {"job": job, "configuration_hash": identity, "status": "success",
                                            "result": result, "calibration": calibration_result, "mechanical": mechanical}
                                artifact["mechanisms"] = {
                                    "attention": a, "evaluation": e, "ai_uncertainty": u,
                                    "coupling": coupling,
                                    "feedback": ("identity" if not feedback_enabled else
                                                 "initial" if current.fixed_initial_feedback else current.feedback_mode),
                                    "uncertainty": current.uncertainty_mode, "process_noise_scale": current.noise_scale,
                                }
                                artifact["realized_trace_hash"] = realized_trace
                                if config.get("logging", {}).get("save_trajectory", True):
                                    artifact["trajectory"], artifact["signals"] = trajectory, signals
                                validate_artifact(artifact)
                                atomic_json(path, artifact)
                                completed += 1
                            except Exception as exc:
                                provider_details = {}
                                if isinstance(exc, SignalProviderError):
                                    provider_details = {"provider_error_type": exc.provider_error_type,
                                                        "status_code": exc.status_code}
                                failure_artifact = {"job": job, "configuration_hash": identity, "status": "failure",
                                    "stop_reason": "provider_failure" if isinstance(exc, SignalProviderError) else "invalid_state",
                                    "error_type": type(exc).__name__, **provider_details}
                                validate_artifact(failure_artifact)
                                atomic_json(path, failure_artifact)
                                failed += 1
    return {"completed": completed, "failed": failed, "skipped": skipped, "cancelled": cancelled,
            "output": str(output)}
