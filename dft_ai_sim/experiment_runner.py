"""Run explicitly authorized trajectories using the existing DFT simulation."""
from __future__ import annotations

from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import tempfile
import threading

import numpy as np
import pandas as pd

from .config import SCENARIO_LIBRARY, SimulationConfig
from .dynamics import build_comparison_matrix
from .experiment_config import CALIBRATED_CONDITIONS, E1_PAIRED, LIVE_TYPES, condition_settings, make_plan, project_path
from .interventions import InterventionInput, calibrate, initial_perturbations
from .mapping import (build_initial_attention, build_initial_evaluation, build_initial_preference,
                      build_initial_uncertainty, map_row_to_attribute_profile)
from .mechanical_baseline import evaluation_metrics, fixed_reference_solution, replay_evaluation
from .research_data import canonical, digest, preprocess_for_research, random_stream, sample_batches
from .research_providers import SignalProviderError, create_provider, preflight_models, set_request_context, UnusedSignals
from .token_budget import BudgetExhausted, ModelPaused, RequestLedger, RunStopped, UnknownRequest, request_lock
from .research_workers import run_jobs
from .runtime_archive import RequestArchive, sync_directory
from .recovery import RoundJournal, check_disk, recovery_settings
from .output_schema import validate_artifact, validate_manifest
from .simulation import compute_prior_certainty_score, run_single_subject_simulation
from .scenarios import conflict_metrics, resolve_scenario
from .signal_bank import read_bank, require_coverage, task_hash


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
            handle.close()
            temporary.unlink(missing_ok=True)
            raise
    try:
        os.replace(temporary, path)
        sync_directory(path.parent)
    finally:
        temporary.unlink(missing_ok=True)


def initial_provider_state(row, scenario, config):
    profile = map_row_to_attribute_profile(row, config=config)
    w0 = build_initial_attention(profile)
    m0 = build_initial_evaluation(profile, scenario)
    return {"subject_id": str(row["subject_id"]), "attribute_profile": profile, "W0_h": w0, "W_t_h": w0,
             "M_t_h": m0, "P_t_h": build_initial_preference(profile, scenario),
             "U_t_h": build_initial_uncertainty(profile, scenario), "ai_history": []}


def _calibration_inputs(row, scenario, config, provider, rounds):
    state = initial_provider_state(row, scenario, config)
    w0, m0 = state["W0_h"], state["M_t_h"]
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
    result.update(original_lambda=params.lambda_h, original_beta=params.beta_0,
                  calibration_status="matched" if result["matched"] else "unmatched",
                  calibrated_lambda=result["lambda_h"] if result["matched"] else None,
                  calibrated_beta=result["beta_0"] if result["matched"] else None,
                  calibration_target=result["target"], reachable_range=result["estimated_ranges"],
                  unmatched_reason=result["reason"])
    result["initial_before_mean_l2"] = np.mean([
        [perturbation["attention_l2"], perturbation["evaluation_l2"]]
        for perturbation in (initial_perturbations(case, params) for case in cases)
    ], axis=0)
    matched_params = replace(params, lambda_h=result["lambda_h"], beta_0=result["beta_0"])
    result["initial_after_mean_l2"] = np.mean([
        [perturbation["attention_l2"], perturbation["evaluation_l2"]]
        for perturbation in (initial_perturbations(case, matched_params) for case in cases)
    ], axis=0) if result["matched"] else None
    result["initial_attention_strength"], result["initial_evaluation_strength"] = result["initial_before_mean_l2"]
    result["calibrated_attention_strength"], result["calibrated_evaluation_strength"] = (
        result["initial_after_mean_l2"] if result["matched"] else (None, None))
    return result


def _provider(config, scenario_name, scenario, simulation, allow_live, ledger=None, replay_records=None):
    spec = dict(config["provider"])
    if spec["provider_type"] == "replay":
        spec["scenario_id"] = scenario_name
    return create_provider(spec, scenario, simulation, allow_live=allow_live, ledger=ledger, replay_records=replay_records,
                           state_source="synthetic" if config["data"].get("synthetic") else "questionnaire")


def _mechanical(trajectory, simulation):
    if not trajectory:
        return []
    initial = np.asarray(trajectory[0]["M0_h"])
    fixed_w = np.asarray(trajectory[0]["W0_h"])
    first_reference = np.asarray(trajectory[0]["M_t_ai"])
    dynamic_weights = [step["W_for_evaluation"] for step in trajectory]
    references = [np.asarray(step["M_t_ai"]) for step in trajectory]
    b1 = list(replay_evaluation(initial, [fixed_w] * len(trajectory), [first_reference] * len(trajectory), simulation))
    b2 = list(replay_evaluation(initial, dynamic_weights, references, simulation))
    output = []
    for index, step in enumerate(trajectory):
        matrices = {"b0": initial, "b1": b1[index], "b2": b2[index], "b3": np.asarray(step["M_t_h"])}
        analytic = fixed_reference_solution(initial, first_reference, fixed_w, simulation.beta_0, index + 1)
        output.append({"round_t": step["round_t"], "counterfactual_extension": step.get(
                           "counterfactual_extension", False), "stop_reason": step.get("stop_reason"),
                       **matrices, "b1_analytic": analytic,
                       "b1_analytic_error_l2": float(np.linalg.norm(b1[index] - analytic)),
                       "b2_matches_b3": bool(np.allclose(b2[index], step["M_t_h"])),
                       **{f"metrics_{name}": evaluation_metrics(
                           initial, matrix, references[index], fixed_w,
                           choice=step["option_names"].index(step["winner_option"]) if name == "b3" else None,
                       ) for name, matrix in matrices.items()}})
    return output


def prepare_subjects(config, input_path, input_hash, reference_path):
    mode = config["data"].get("mode", "corrected")
    raw = pd.read_csv(input_path, dtype={"subject_id": "string"} if mode == "corrected" else None)
    reference = None
    if reference_path:
        reference = json.loads(Path(reference_path).read_text(encoding="utf-8"))
        reference = reference.get("normalization", reference)
    data, data_audit = preprocess_for_research(raw, mode, source_hash=input_hash, reference=reference,
                                              duplicate_row_ids=config["data"].get("duplicate_row_ids", "reject"))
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
    return data, data_audit


def sample_subjects(config, data, seed):
    sampling = config.get("sampling", {})
    return sample_batches(data, mode=sampling.get("mode", "fixed"),
        size=sampling.get("size"), batches=sampling.get("batches", 1), seed=seed,
        strata=sampling.get("strata", "prior_group"))


def scientific_config(config):
    excluded_provider_fields = {"token_budget", "path", "api_key_env"}
    if "execution_mode" in config:
        excluded_provider_fields |= {"max_concurrency", "concurrency", "requests_per_minute"}

    def provider(spec):
        return {key: {name: provider(model) for name, model in item.items()} if key == "models" else item
                for key, item in spec.items() if key not in excluded_provider_fields}
    return {**{key: value for key, value in config.items() if key not in {"budget", "provider", "recovery", "output"}},
            "provider": provider(config["provider"]),
            "simulation": {key: value for key, value in config.get("simulation", {}).items() if key != "stop_signal_file"},
            "data": {key: value for key, value in config["data"].items() if key not in {"path", "normalization_path"}},
            "experiment": {key: value for key, value in config["experiment"].items() if key != "reference_manifest"}}


def recovery_engine_signature():
    root = Path(__file__).parent
    sources = [root / name for name in ("simulation.py", "dynamics.py", "mapping.py", "interventions.py",
                                       "research_providers.py", "research_data.py", "structured_signals.py")]
    sources.extend(sorted((root / "prompts").glob("*.md")))
    return digest({"numpy": np.__version__, "pandas": pd.__version__,
                   "sources": {path.name: path.read_text(encoding="utf-8") for path in sources}})


def _stops_run(reason, scope):
    return scope == "global" or reason in {"user_cancelled", "interrupted", "request_outcome_unknown"}


def run_experiment(config, *, execute=False, allow_live=False, resume=False, _ledger=None):
    plan = make_plan(config)
    if not execute:
        raise PermissionError("Execution requires --execute")
    if plan["execution_mode"] == "signal_bank_replay" and plan["requires_live"]:
        raise ValueError("Use signals capture for stage A. Replay execution requires a replay provider.")
    if config.get("execution_mode") == "signal_bank_replay":
        specs = config["provider"].get("models", {"single": config["provider"]})
        if any(spec["provider_type"] != "replay" for spec in specs.values() if spec.get("enabled", True)):
            raise ValueError("Stage B requires a Signal Bank for every enabled model")
    if plan.get("requires_live") and not allow_live:
        raise PermissionError("Live requests require --allow-live")
    if plan.get("requires_live") and _ledger is None and plan["provider"] != "multi":
        preflight_models(config)
    if plan.get("requires_live") and config.get("stage") in {"pilot", "research"}:
        budget = config.get("budget", {})
        if not {"max_global_requests", "max_global_tokens"} <= budget.keys():
            raise ValueError("Live pilot and research execution require global request and token limits")
    if _ledger is None:
        root = Path(plan["output_path"])
        ledger_path = root / "request_usage.jsonl"
        with request_lock(root / ".request.lock"):
            if ledger_path.exists() and not resume:
                raise FileExistsError("Request ledger already exists. Use --resume")
            run_file = root / "run_configuration.json"
            prior = json.loads(run_file.read_text(encoding="utf-8")) if run_file.exists() else {}
            engine = recovery_engine_signature()
            if prior.get("engine_signature", engine) != engine:
                raise ValueError("Resume requires the original engine, prompt and dependency versions")
            if prior and scientific_config(prior["configuration"]) != scientific_config(config):
                raise ValueError("Cannot resume with changed mathematical or model configuration")
            check_disk(root, 0 if prior else plan["archiving"]["estimated_storage_bytes"] + plan["recovery"]["estimated_storage_bytes"])
            recovery = recovery_settings(config)
            budget = config.get("budget", {})
            parallel = budget.get("max_concurrency", 1) > 1 or config.get("execution_mode") == "signal_bank_replay" or (
                "execution_mode" not in config and plan["provider"] == "multi"
                and int(os.environ.get("LLM_MODEL_PARALLELISM", "1")) > 1)
            with RequestLedger(ledger_path, budget, parallel=parallel,
                               isolate_unknown=recovery["unknown_request_policy"] == "skip_affected_trajectory",
                               unknown_threshold=recovery["max_consecutive_unknown_per_model"],
                               archive=RequestArchive(root, plan["archiving"]["mode"])) as ledger:
                ledger.recover_archived_requests()
                ledger.mark_interrupted_requests()
                ledger.unknown_policy = recovery["unknown_request_policy"]
                run_id_path = root / "run_id.json"
                if resume and run_id_path.exists():
                    ledger.run_id = json.loads(run_id_path.read_text(encoding="utf-8"))["run_id"]
                if not run_id_path.exists():
                    atomic_json(run_id_path, {"run_id": ledger.run_id})
                ledger.progress_root = root
                ledger.total_jobs = plan["estimated_trajectories"]
                ledger.completed_jobs = sum(1 for path in root.glob("**/trajectories/*.json")
                                            if json.loads(path.read_text(encoding="utf-8")).get("status") == "success") if resume else 0
                previous_changes = prior.get("changes", [])
                operational = {key: config.get(key) for key in ("budget", "recovery", "output")}
                if prior and prior.get("operational") != operational:
                    from .token_budget import utc_timestamp
                    previous_changes.append({"timestamp": utc_timestamp(), "previous": prior.get("operational"), "current": operational})
                atomic_json(run_file, {"configuration": config, "trajectories": ledger.total_jobs,
                                       "changes": previous_changes, "operational": operational, "engine_signature": engine})
                return run_experiment(config, execute=True, allow_live=allow_live, resume=resume, _ledger=ledger)
    if config.get("stage") == "research" and plan["experiment"] == "e0" and not config["experiment"].get("reference_manifest"):
        raise ValueError("Historical E0 requires a verified reference manifest")
    if "random_seeds" in config:
        children = {}
        for seed in config["random_seeds"]:
            child = {k: v for k, v in config.items() if k != "random_seeds"}
            child["simulation"] = {**config.get("simulation", {}), "random_seed": seed}
            child["output"] = str(Path(plan["output_path"]) / f"seed_{seed}")
            children[str(seed)] = run_experiment(child, execute=True, allow_live=allow_live,
                resume=resume and Path(child["output"]).exists(), _ledger=_ledger)
            if children[str(seed)].get("stop_reason") in {"user_cancelled", "interrupted", "request_outcome_unknown"} or children[str(seed)].get("budget_scope") == "global" or (
                    plan["provider"] != "multi" and children[str(seed)].get("stop_reason") == "budget_exhausted"):
                break
        return _report_children(plan, _ledger, "seeds", children)
    if plan["provider"] == "multi":
        models = {name: {k: v for k, v in spec.items() if k != "enabled"}
                  for name, spec in config["provider"]["models"].items() if spec.get("enabled", True)}
        if not models:
            raise ValueError("Select at least one enabled model for E6")
        if not allow_live and any(spec["provider_type"] in LIVE_TYPES for spec in models.values()):
            raise PermissionError("Live requests require --allow-live")
        def run_model(name, spec):
            model_output = Path(config.get("output", "outputs/research")) / digest(name)[:16]
            model_config = {**config, "provider": spec, "output": str(model_output),
                            "experiment": {**config["experiment"], "model_label": name}}
            if spec["provider_type"] in LIVE_TYPES:
                try:
                    preflight_models(model_config)
                except ValueError as exc:
                    return {"failed": 1, "stop_reason": "provider_failure", "reason": str(exc)}
            return run_experiment(model_config, execute=True, allow_live=allow_live,
                                  resume=resume and model_output.exists(), _ledger=_ledger)

        results = {}
        requested_workers = len(models) if _ledger.parallel else 1
        for (name, _), result in run_jobs(models.items(), lambda item: run_model(*item), requested_workers, _ledger.stop_event):
            results[name] = result
            if _stops_run(result.get("stop_reason"), result.get("budget_scope")):
                _ledger.stop_event.set()
        return _report_children(plan, _ledger, "models", results)
    if plan["provider"] in LIVE_TYPES and not allow_live:
        raise PermissionError("Live requests require --allow-live")
    output = Path(plan["output_path"])
    input_hash = file_hash(plan["input_path"])
    inputs = {"data": input_hash}
    if plan["provider"] == "replay":
        inputs["replay"] = file_hash(config["provider"]["path"])
        expected_hash = config["provider"].get("expected_bank_sha256")
        if "expected_bank_sha256" in config["provider"] and inputs["replay"] != expected_hash:
            raise ValueError("Signal Bank file hash differs from the captured manifest")
    reference_path = config["data"].get("normalization_path")
    if reference_path:
        inputs["normalization"] = file_hash(reference_path)
    history_path = config["experiment"].get("reference_manifest")
    historical_reference = None
    if history_path:
        inputs["historical_reference"] = file_hash(history_path)
        historical_reference = json.loads(Path(history_path).read_text(encoding="utf-8"))
        if config.get("stage") == "research":
            from .experiment_config import validate_historical_reference
            validate_historical_reference(historical_reference, config, inputs)
    scientific = scientific_config(config)
    identity = digest({"configuration": scientific, "inputs": inputs})
    manifest_path = output / "manifest.json"
    previous = None
    if manifest_path.exists():
        previous = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not resume:
            raise FileExistsError("Output already exists. Use --resume for the same configuration")
        previous_configuration = scientific_config(previous["configuration"])
        if previous["inputs"] != inputs or previous_configuration != scientific:
            raise ValueError("Cannot resume with changed configuration or input data")
        identity = previous["configuration_hash"]
    data, data_audit = prepare_subjects(config, plan["input_path"], input_hash, reference_path)
    seed = config.get("simulation", {}).get("random_seed", 42)
    batches, sampling_audit = sample_subjects(config, data, seed)
    scenario_specs = config.get("scenarios", ["wellbeing_default"])
    scenarios = dict(resolve_scenario(spec, seed) for spec in scenario_specs)
    replay_records = None
    if plan["provider"] == "replay":
        replay_records = read_bank(config["provider"]["path"], replay_only=True)
        if config.get("stage") in {"pilot", "research"} or config.get("signal_request_strategy") == "shared_reference":
            subjects = pd.concat(batches)["subject_id"].astype(str).unique()
            for name, scenario in scenarios.items():
                require_coverage(replay_records, config["provider"], subjects, name, scenario,
                                 plan["max_rounds_per_trajectory"])
    output.mkdir(parents=True, exist_ok=True)
    if not manifest_path.exists():
        manifest = {"configuration_hash": identity, "configuration": config, "run_id": _ledger.run_id,
                    "execution_mode": plan["execution_mode"],
                    "inputs": inputs, "plan": plan, "data_audit": data_audit,
                    "historical_reference": historical_reference,
                    "sampling_audit": sampling_audit, "python": platform.python_version(),
                    "numpy": np.__version__, "pandas": pd.__version__}
        validate_manifest(manifest)
        atomic_json(manifest_path, manifest)
    atomic_json(output / "resolved_configuration.json", config)
    atomic_json(output / "data_audit.json", data_audit)
    atomic_json(output / "sampling_audit.json", sampling_audit)
    counts = dict(completed=0, failed=0, skipped=0, cancelled=0)
    scheduled = set()
    sim_defaults = config.get("simulation", {})
    archive_mode = plan["archiving"]["mode"]
    recovery = recovery_settings(config)
    for scenario_name in plan["scenarios"]:
        scenario = scenarios[scenario_name]
        scenario_hash = task_hash(scenario)
        selected = pd.concat(batches).drop_duplicates(subset=["subject_id"])
        profile_config = replace(SimulationConfig(), **config.get("simulation", {}))
        profiles = [map_row_to_attribute_profile(row, config=profile_config) for _, row in selected.iterrows()]
        weights = np.asarray([build_initial_attention(profile) for profile in profiles])
        atomic_json(output / "scenarios" / (digest(scenario_name) + ".json"),
                    {"scenario_id": scenario_name, "random_seed": seed, "definition": scenario,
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
                            provider = _provider({**config, "provider": provider_spec}, scenario_name, scenario, base,
                                                 allow_live, _ledger, replay_records)
                            cohort_result = _calibrate_rows(
                                (row for _, row in batch.iterrows()), scenario, base, provider, calibration_config)
                        except SignalProviderError as exc:
                            cohort_result = {"matched": False, "calibration_status": "unmatched",
                                             "reason": exc.provider_error_type}
                        except (ValueError, KeyError, OSError) as exc:
                            cohort_error = exc
                    provider_local = threading.local()
                    provider_kind = provider_spec["provider_type"]
                    model_label = config["experiment"].get("model_label") or provider_spec.get("model_label") or provider_spec.get("model_id")
                    workers = _ledger.worker_count(provider_spec, plan["execution_mode"])
                    def jobs():
                        for _, row in batch.iterrows():
                            for condition in plan["conditions"]:
                                job = {"subject_id": str(row["subject_id"]), "scenario_id": scenario_name,
                                       "model_label": config["experiment"].get("model_label"),
                                       "model_id": provider_spec.get("model_id") or provider_spec.get("expected_model_id"),
                                       "conflict_level": scenario.get("conflict_level", "custom"),
                                       "task_hash": scenario_hash,
                                       "prior_group": str(row["prior_group"]),
                                       "calibration_target": calibration_config.get("target"),
                                       "sampling_batch": batch_index, "replicate_id": replicate, "condition": condition,
                                       "parameters": parameters, "signal_trace_id": "pending", "random_seed": seed}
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
                                if shared_schedule and previous is not None:
                                    previous_provider = previous["configuration"]["provider"]
                                    job["signal_schedule_id"] = digest({**{key: job[key] for key in ("scenario_id", "subject_id", "sampling_batch", "replicate_id")},
                                        "provider": {key: value for key, value in previous_provider.items() if key != "confidence_override"},
                                        "input_hash": input_hash, "seed": seed})
                                job_id = digest(job)
                                if job_id not in scheduled:
                                    scheduled.add(job_id)
                                    yield row, condition, job, job_id

                    def run_job(item):
                        row, condition, job, job_id = item
                        path = output / "trajectories" / (job_id + ".json")
                        if path.exists() and resume:
                            existing = json.loads(path.read_text(encoding="utf-8"))
                            if existing.get("status") == "success":
                                if existing.get("configuration_hash") != identity:
                                    raise ValueError("Completed result has a different configuration hash")
                                return "skipped", None, None
                            if existing.get("status") == "failure" and not recovery["retry_failed"]:
                                return "failed", None, None
                        calibration_result = cohort_result
                        setup_error = cohort_error
                        provider = getattr(provider_local, 'live', None)
                        if setup_error is None and provider is None:
                            try:
                                provider = _provider({**config, "provider": provider_spec}, scenario_name, scenario, base,
                                                     allow_live, _ledger, replay_records)
                                if provider_spec["provider_type"] in LIVE_TYPES:
                                    provider_local.live = provider
                            except Exception as exc:
                                setup_error = exc
                        if provider is not None and calibration_config.get("enabled") and cohort_result is None:
                            try:
                                calibration_result = _calibrate_rows([row], scenario, base, provider, calibration_config)
                            except SignalProviderError as exc:
                                calibration_result = {"matched": False, "calibration_status": "unmatched",
                                                      "reason": exc.provider_error_type}
                        if setup_error is not None:
                            provider_details = {}
                            if isinstance(setup_error, SignalProviderError):
                                provider_details = {"provider_error_type": setup_error.provider_error_type,
                                                    "status_code": setup_error.status_code}
                            atomic_json(path, {"job": job, "configuration_hash": identity, "status": "failure",
                                "stop_reason": "provider_failure" if isinstance(setup_error, SignalProviderError)
                                    else "invalid_configuration", "error_type": type(setup_error).__name__,
                                **provider_details})
                            return "failed", None, None
                        a, e, u, coupling, feedback_enabled, condition_noise_scale = condition_settings(condition)
                        current = replace(base, use_ai_attention=a, use_ai_evaluation=e,
                                          use_ai_uncertainty=u, coupling_mode=coupling,
                                          experiment_mode=condition if condition in {
                                              "human_only", "attention_only", "evaluation_only"} else "full_ai",
                                          feedback_enabled=feedback_enabled,
                                          fixed_initial_feedback=condition == "strict_dual_path_feedback_fixed",
                                          fixed_ai_evaluation=condition == "dynamic_attention_fixed_evaluation",
                                          noise_scale=base.noise_scale if condition_noise_scale is None
                                          else condition_noise_scale)
                        use_calibration = condition in CALIBRATED_CONDITIONS or (
                            not set(config["experiment"].get("conditions", [])) & set(E1_PAIRED[1:])
                            and condition != "human_only")
                        if use_calibration and calibration_result and calibration_result["matched"]:
                            current = replace(current, lambda_h=calibration_result["lambda_h"],
                                              beta_0=calibration_result["beta_0"])
                        if use_calibration and calibration_result and not calibration_result["matched"]:
                            artifact = {"job": job, "configuration_hash": identity,
                                        "status": "calibration_unmatched",
                                        "calibration": calibration_result}
                            validate_artifact(artifact)
                            atomic_json(path, artifact)
                            return "failed", None, None
                        def noise(round_t, size):
                            return random_stream(seed, "process_noise", job["subject_id"], scenario_name,
                                                 batch_index, replicate, round_t).normal(size=size)
                        partial = []
                        def observe(step, signal):
                            if archive_mode == "full":
                                partial.append({"state": step, "signal": signal})
                            elif archive_mode == "signals_only":
                                partial.append({"signal": signal})
                        journal = RoundJournal(output / "round_checkpoints" / job_id, {
                            "job_id": job_id, "run_id": _ledger.run_id, "configuration_hash": identity,
                            "experiment_id": plan["experiment"], "job": job.copy(),
                            "lambda_h": current.lambda_h, "beta_0": current.beta_0,
                            "mechanisms": [a, e, u], "coupling_mode": coupling,
                            "feedback_mode": current.feedback_mode, "uncertainty_mode": current.uncertainty_mode,
                        }, recovery["checkpoint_interval_rounds"])
                        restored = journal.load() if resume else None
                        if journal.damaged_tail:
                            from .token_budget import utc_timestamp
                            (journal.path / journal.damaged_tail).rename(journal.path / (journal.damaged_tail + ".damaged"))
                            atomic_json(journal.path / "recovery_event.json", {"timestamp": utc_timestamp(),
                                "damaged_tail": journal.damaged_tail, "last_completed_round": journal.last})
                        def progress(status):
                            from .token_budget import utc_timestamp
                            _ledger.write_progress(output, {
                                "status": status, "job_id": job_id, "job": journal.identity["job"],
                                "run_id": _ledger.run_id, "timestamp": utc_timestamp(),
                                "last_completed_round": journal.last, "maximum_rounds": current.max_rounds,
                                "completed_trajectories": _ledger.completed_jobs, "total_trajectories": _ledger.total_jobs,
                                "usage": _ledger.usage_snapshot()})
                        def commit_round(step, signal, engine):
                            last = journal.last
                            journal.stage(step, signal, engine)
                            if last != journal.last:
                                progress("running")
                        def check_stop():
                            check_disk(_ledger.progress_root)
                            return (_ledger.stop_event.is_set()
                                    or (_ledger.progress_root / ".stop_run").exists()
                                    or project_path(current.stop_signal_file).is_file())
                        progress("running")
                        try:
                            skip_signals = config.get("signal_request_strategy") == "required_signals_only" and not (a or e or u)
                            context = {**job, "experiment": plan["experiment"]}
                            if "execution_mode" in config:
                                context["execution_mode"] = plan["execution_mode"]
                            set_request_context(provider, context)
                            result, trajectory, signals = run_single_subject_simulation(
                                row, scenario, current, output, UnusedSignals(scenario) if skip_signals else provider,
                                paired_noise=None if plan["experiment"] == "e0" else noise,
                                round_observer=observe, validate_state=True,
                                cancel_check=check_stop, resume_state=restored, checkpoint_callback=commit_round,
                                intervention_diagnostics=bool(archive_mode == "full" or calibration_result or config.get(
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
                                trace_spec = previous["configuration"]["provider"] if previous is not None else provider_spec
                                job["signal_trace_id"] = digest({
                                    "source": {k: v for k, v in trace_spec.items() if k != "confidence_override"},
                                    "replay_digest": inputs.get("replay"),
                                })
                            else:
                                job["signal_trace_id"] = realized_trace
                            for step, signal in zip(trajectory, signals, strict=True):
                                step.update({
                                    "run_id": _ledger.run_id, "experiment_id": plan["experiment"],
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
                                journal.flush()
                                atomic_json(path, {"job": job, "configuration_hash": identity,
                                                   "status": "cancelled", "stop_reason": "user_cancelled",
                                                   "result": result, "partial_rounds": partial})
                                progress("cancelled")
                                return "cancelled", "user_cancelled", None
                            mechanical = _mechanical(trajectory, current) if plan["experiment"] == "e3" else None
                            artifact = {"job": job, "configuration_hash": identity, "status": "success",
                                        "execution_mode": plan["execution_mode"],
                                        "result": result, "calibration": calibration_result, "mechanical": mechanical}
                            artifact["mechanisms"] = {
                                "attention": a, "evaluation": e, "ai_uncertainty": u,
                                "coupling": coupling,
                                "feedback": ("identity" if not feedback_enabled else
                                             "initial" if current.fixed_initial_feedback else current.feedback_mode),
                                "uncertainty": current.uncertainty_mode, "process_noise_scale": current.noise_scale,
                            }
                            artifact["realized_trace_hash"] = realized_trace
                            artifact["ai_reference_available"] = not skip_signals
                            artifact["signal_protocol"] = {
                                "mode": "not_requested" if skip_signals else provider_kind,
                                "context_mode": provider_spec.get("context_mode", "task_only")
                                    if provider_kind in LIVE_TYPES else provider_kind,
                                "state_source": "synthetic" if config["data"].get("synthetic") else "questionnaire",
                                "dynamic_feedback": (provider_kind in LIVE_TYPES and
                                    provider_spec.get("context_mode", "task_only") != "task_only" and not skip_signals)}
                            artifact["applied_parameters"] = {"lambda_h": current.lambda_h, "beta_0": current.beta_0}
                            artifact["archive_mode"] = archive_mode
                            if archive_mode == "full" and config.get("logging", {}).get("save_trajectory", True):
                                artifact["trajectory"], artifact["signals"] = trajectory, signals
                            elif archive_mode == "signals_only":
                                artifact["signal_records"] = [{**signal, "counterfactual_extension": step.get(
                                    "counterfactual_extension", False)} for signal, step in zip(signals, trajectory, strict=True)]
                            if provider_kind == "replay":
                                _ledger.note_reuses(
                                    ({**job, "round_t": signal["round_t"], "experiment_id": plan["experiment"]}, source, "replay")
                                    for signal in signals for source in (
                                        signal.get("llm_audit", {}).get("replay_metadata", {}).get("source_usage") or [{}]
                                    )
                                )
                            validate_artifact(artifact)
                            atomic_json(path, artifact)
                            _ledger.finish_job()
                            progress("completed")
                            shutil.rmtree(journal.path, ignore_errors=True)
                            return "completed", None, None
                        except KeyboardInterrupt:
                            journal.flush()
                            progress("interrupted")
                            return "cancelled", "interrupted", None
                        except BudgetExhausted as exc:
                            journal.flush()
                            progress("budget_exhausted")
                            atomic_json(path, {"job": job, "configuration_hash": identity,
                                "status": "budget_exhausted", "stop_reason": "budget_exhausted",
                                "budget_reason": str(exc), "budget_scope": exc.scope, "partial_rounds": partial})
                            return None, "budget_exhausted", exc.scope
                        except UnknownRequest as exc:
                            journal.flush()
                            progress("request_outcome_unknown")
                            atomic_json(path, {"job": job, "configuration_hash": identity,
                                "status": "request_outcome_unknown", "stop_reason": "request_outcome_unknown", "reason": str(exc)})
                            if exc.policy != "skip_affected_trajectory":
                                return None, "request_outcome_unknown", None
                            return "failed", None, None
                        except ModelPaused:
                            journal.flush()
                            return None, "model_paused", "model"
                        except RunStopped:
                            journal.flush()
                            return "cancelled", "user_cancelled", None
                        except OSError:
                            raise
                        except Exception as exc:
                            journal.flush()
                            progress("failed")
                            provider_details = {}
                            if isinstance(exc, SignalProviderError):
                                provider_details = {"provider_error_type": exc.provider_error_type,
                                                    "status_code": exc.status_code}
                            failure_artifact = {"job": job, "configuration_hash": identity, "status": "failure",
                                "stop_reason": "provider_failure" if isinstance(exc, SignalProviderError) else "invalid_state",
                                "error_type": type(exc).__name__, "partial_rounds": partial, **provider_details}
                            validate_artifact(failure_artifact)
                            if isinstance(exc, SignalProviderError) and exc.code:
                                failure_artifact["provider_error_code"] = exc.code
                            atomic_json(path, failure_artifact)
                            return "failed", None, None
                    stop = (None, None)
                    def stopping():
                        return _ledger.stop_event.is_set() or stop[0] is not None or model_label in _ledger.paused_models

                    for _, (status, reason, scope) in run_jobs(jobs(), run_job, workers, _ledger.stop_event, should_stop=stopping):
                        if status:
                            counts[status] += 1
                        if reason and (stop[0] is None or scope == "global"):
                            stop = reason, scope
                            if _stops_run(reason, scope):
                                _ledger.stop_event.set()
                    if stop[0] or model_label in _ledger.paused_models or _ledger.stop_event.is_set():
                        reason, scope = stop if stop[0] else (("model_paused", "model") if model_label in _ledger.paused_models
                                                              else ("user_cancelled", None))
                        return _report_run(output, plan, _ledger, **counts, stop_reason=reason, budget_scope=scope,
                                           model_label=config["experiment"].get("model_label"), random_seed=seed)
    return _report_run(output, plan, _ledger, **counts,
                       model_label=config["experiment"].get("model_label"), random_seed=seed)


def _report_children(plan, ledger, name, children):
    result = {key: sum(child.get(key, 0) for child in children.values())
              for key in ("completed", "failed", "skipped", "cancelled")}
    stopped = any(child.get("stop_reason") == "budget_exhausted" for child in children.values())
    stop = next((child["stop_reason"] for child in children.values() if child.get("stop_reason") in
                 {"user_cancelled", "interrupted", "request_outcome_unknown"}), None)
    scope = "global" if any(child.get("budget_scope") == "global" for child in children.values()) else (
        "model" if any(child.get("budget_scope") == "model" for child in children.values()) else None)
    if scope == "global":
        stop = "budget_exhausted"
    elif stop is None and any(child.get("stop_reason") == "model_paused" for child in children.values()):
        stop = "model_paused"
    return {name: children, **_report_run(Path(plan["output_path"]), plan, ledger, **result,
            stop_reason=stop or ("budget_exhausted" if stopped else None), budget_scope=scope,
            random_seed=plan.get("random_seed") if name == "models" else None)}


def _report_run(output, plan, ledger, completed, failed, skipped, cancelled, stop_reason=None, budget_scope=None,
                model_label=None, random_seed=None):
    checkpoint = {"completed_trajectories": completed + skipped,
                  "pending_trajectories": plan["estimated_trajectories"] - completed - skipped - failed,
        "stop_reason": stop_reason, "budget_scope": budget_scope, "run_id": ledger.run_id,
        "execution_mode": plan["execution_mode"]}
    atomic_json(output / "checkpoint.json", checkpoint)
    ledger.write_reports(output, plan["token_budget"], **checkpoint, model_label=model_label, random_seed=random_seed)
    return {"completed": completed, "failed": failed, "skipped": skipped, "cancelled": cancelled,
            "output": str(output), "stop_reason": stop_reason, "budget_scope": budget_scope, "run_id": ledger.run_id,
            "execution_mode": plan["execution_mode"]}
