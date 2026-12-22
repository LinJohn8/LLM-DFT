"""Capture, validate and export subject-indexed signals before artificial interventions."""
from __future__ import annotations

import json
import os
from pathlib import Path
import threading

from .research_data import canonical, digest
from .research_providers import SIGNAL_KEYS, validate_payload

PROTOCOLS = {"constant_reference", "fixed_temporal_sequence", "recorded_live_trace"}
REPLAY_METADATA = {"provider_type", "provider", "model_id", "model", "model_version", "model_label",
                   "capture_protocol", "source_condition", "context_mode", "prompt_version",
                   "original_decision_round", "task_hash", "generation_mode", "generation_settings_hash",
                   "generation_status", "status", "constant_horizon"}


def record_key(record):
    return tuple(str(record[key]) for key in ("subject_id", "scenario_id", "round_t", "signal_source_id", "signal_trace_id"))


def replay_record(records, key):
    row = records.get(key)
    if row is None:
        first = records.get((*key[:2], "1", *key[3:]))
        if first and first.get("capture_protocol") == "constant_reference" and int(key[2]) <= first.get("constant_horizon", 0):
            return first
    return row


def read_bank(path, *, replay_only=False):
    records = {}
    with Path(path).open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            record = json.loads(line)
            key = record_key(record)
            if key in records:
                raise ValueError(f"Duplicate replay key on line {line_number}: {key}")
            values = {name: record[name] for name in SIGNAL_KEYS}
            if record.get("signal_hash", digest(values)) != digest(values):
                raise ValueError(f"Replay signal hash mismatch on line {line_number}")
            try:
                validate_payload(values, len(values["M_t_ai"]), len(values["A_t_ai"]))
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Invalid signal dimensions or values on line {line_number}") from exc
            if "schema_version" in record:
                if type(record["round_t"]) is not int or record["round_t"] < 1:
                    raise ValueError("Signal round must be positive")
                if record["schema_version"] != 1 or record.get("capture_protocol") not in PROTOCOLS:
                    raise ValueError("Unsupported signal bank schema or protocol")
                if "constant_horizon" in record and (
                    record["capture_protocol"] != "constant_reference" or record["round_t"] != 1
                    or type(record["constant_horizon"]) is not int or record["constant_horizon"] < 1
                ):
                    raise ValueError("Invalid constant reference horizon")
                if any(field not in record for field in ("provider_type", "model_id", "model_label",
                        "source_condition", "context_mode", "prompt_hash", "generation_mode",
                        "generation_settings", "original_signal", "validated_signal", "signal_hash",
                        "request_usage", "generation_status", "state_source")):
                    raise ValueError(f"Incomplete signal bank record on line {line_number}")
                if digest(record["validated_signal"]) != record["signal_hash"]:
                    raise ValueError(f"Validated signal differs on line {line_number}")
                if "original_signal_hash" in record and digest(record["original_signal"]) != record["original_signal_hash"]:
                    raise ValueError(f"Original signal hash mismatch on line {line_number}")
            if replay_only:
                records[key] = {**values, **{name: record[name] for name in REPLAY_METADATA if name in record},
                                "request_usage": [{name: request.get(name) for name in ("request_id", "total_tokens")}
                                                  for request in record.get("request_usage", [])]}
            else:
                records[key] = record
    return records


def repair_incomplete_tail(path):
    with Path(path).open("r+b") as handle:
        while line := handle.readline():
            if line.endswith(b"\n"):
                continue
            try:
                json.loads(line)
            except (ValueError, UnicodeError):
                handle.truncate(handle.tell() - len(line))
            else:
                handle.write(b"\n")
            handle.flush()
            os.fsync(handle.fileno())


def inspect_bank(path):
    from .experiment_runner import file_hash
    records = read_bank(path)
    if not records:
        raise ValueError("Signal Bank is empty")
    sequences, task_shapes = {}, {}
    for (subject, scenario, time, source, trace), row in records.items():
        shape = len(row["M_t_ai"]), len(row["A_t_ai"])
        if task_shapes.setdefault((source, trace, scenario), shape) != shape:
            raise ValueError("Signal dimensions differ between subjects for the same task and trace")
        group = sequences.setdefault((source, trace, subject, scenario), {"rounds": [], "identity": (
            row.get("model_id", row.get("model")), row.get("prompt_version"), row.get("capture_protocol"),
            len(row["M_t_ai"]), len(row["A_t_ai"]))})
        if group["identity"] != (row.get("model_id", row.get("model")), row.get("prompt_version"),
                row.get("capture_protocol"), len(row["M_t_ai"]), len(row["A_t_ai"])):
            raise ValueError("Mixed dimensions, providers or prompt versions in a trace")
        if row.get("generation_status", row.get("status", "success")) == "success":
            group["rounds"].append(int(time))
        group["last_recorded"] = max(row.get("constant_horizon", int(time)), group.get("last_recorded", 0))
        if row.get("constant_horizon"):
            group["constant_horizon"] = row["constant_horizon"]
    coverage = []
    for (source, trace, subject, scenario), group in sorted(sequences.items()):
        rounds = group["rounds"]
        missing = [] if group.get("constant_horizon") else sorted(set(range(1, group["last_recorded"] + 1)) - set(rounds))
        coverage.append({"signal_source_id": source, "signal_trace_id": trace, "subject_id": subject,
                         "scenario_id": scenario, "first_round": min(rounds, default=None),
                         "last_round": group.get("constant_horizon", max(rounds, default=0)),
                         "missing_rounds": missing, "model_id": group["identity"][0]})
    return {"bank_hash": file_hash(path), "records": len(records), "sequences": len(sequences), "coverage": coverage}


def require_coverage(records, spec, subjects, scenario_id, scenario, rounds):
    missing = []
    for subject in subjects:
        for round_t in range(1, rounds + 1):
            key = (str(subject), scenario_id, str(round_t), str(spec["signal_source_id"]), str(spec["signal_trace_id"]))
            row = replay_record(records, key)
            if row is None or row.get("generation_status", row.get("status", "success")) != "success":
                missing.append(key)
            else:
                validate_payload(row, len(scenario["options"]), len(scenario["attribute_names"]))
                if row.get("task_hash") and row["task_hash"] != task_hash(scenario):
                    raise ValueError("Replay task matrix differs from the captured task")
                for field in ("model_id", "model_version", "prompt_version", "generation_mode", "generation_settings_hash"):
                    expected = spec.get("expected_" + field)
                    actual = row.get(field, row.get("model") if field == "model_id" else None)
                    if expected and actual != expected:
                        label = "model identity" if field == "model_id" else field
                        raise ValueError(f"Replay {label} does not match expected_{field}")
    if missing:
        raise ValueError(f"Missing {len(missing)} required Replay signals; first missing index: {missing[0]}")


def task_hash(scenario):
    return digest({key: scenario[key] for key in ("options", "attribute_names")})


def bank_record(signal, *, subject_id, scenario_id, round_t, source_id, trace_id, protocol,
                source_condition=None, model_label=None, decision_round=None, extension=False, captured_task_hash=None):
    audit = signal.get("llm_audit", signal.get("_audit", {}))
    values = audit.get("validated_signal", {field: signal[field] for field in SIGNAL_KEYS})
    keep = {"signal_type", "prompt_hash", "request_settings", "omitted_options", "reused_attempt",
            "request_id", "structured_output_mode", "state_hash", "validation_status", "repair_reason", "repair_magnitude",
            "request_count", "retry_count", "failed_request_count", "request_latency", "status",
            "usage_available", "usage_mapping", "raw_usage", "input_tokens", "output_tokens",
            "reasoning_tokens", "cached_input_tokens", "total_tokens"}
    requests = [{key: value for key, value in item.items() if key in keep} for item in audit.get("requests", [])]
    return {**values, "schema_version": 1, "provider_type": signal.get("provider"), "model_id": signal.get("model"),
            "model_label": model_label or signal.get("model"), "model_version": audit.get("model_version"),
            "subject_id": str(subject_id),
            "scenario_id": scenario_id, "round_t": round_t, "signal_source_id": source_id,
            "signal_trace_id": trace_id, "capture_protocol": protocol, "source_condition": source_condition,
            "context_mode": audit.get("context_mode", signal.get("mode")), "state_source": audit.get("state_source"),
            "prompt_hash": digest([item.get("prompt_hash") for item in requests]) if requests else None,
            "task_hash": captured_task_hash,
            "prompt_version": audit.get("prompt_version"), "generation_mode": audit.get("generation_mode"),
            "generation_settings": [item.get("request_settings") for item in requests],
            "generation_settings_hash": digest([item.get("request_settings") for item in requests]),
            "original_signal": audit.get("original_signal", values), "validated_signal": values,
            "original_signal_hash": digest(audit.get("original_signal", values)),
            "artificial_noise": audit.get("signal_noise"), "stored_signal_stage": "before_artificial_interventions",
            "signal_hash": digest(values), "request_usage": requests, "generation_status": "success",
            "original_decision_round": decision_round, "counterfactual_extension": extension,
            "shared_scope": "same_subject_and_task_across_configured_conditions"}


def _write_record(handle, row):
    print(canonical(row), file=handle)
    handle.flush()
    os.fsync(handle.fileno())


def _capture_coverage(config, plan):
    from .experiment_runner import file_hash, prepare_subjects, sample_subjects
    from .scenarios import resolve_scenario
    reference = config["data"].get("normalization_path")
    source_hash = file_hash(plan["input_path"])
    data, _ = prepare_subjects(config, plan["input_path"], source_hash, reference)
    batches_by_seed, scenarios = {}, {}
    for seed in config.get("random_seeds", [plan["random_seed"]]):
        batches, _ = sample_subjects(config, data, seed)
        batches_by_seed[str(seed)] = [batch["subject_id"].astype(str).tolist() for batch in batches]
        for spec in config.get("scenarios", ["wellbeing_default"]):
            name, scenario = resolve_scenario(spec, seed)
            if name in scenarios and task_hash(scenarios[name]) != task_hash(scenario):
                raise ValueError(f"Task {name} changes across seeds. Set generation_seed or capture separate banks")
            scenarios[name] = scenario
    subjects = sorted({subject for batches in batches_by_seed.values() for batch in batches for subject in batch})
    return data, scenarios, {"subject_ids": subjects, "batches_by_seed": batches_by_seed,
        "task_hashes": {name: task_hash(scenario) for name, scenario in scenarios.items()}, "data_sha256": source_hash,
        "normalization_sha256": file_hash(reference) if reference else None}


def signal_plan(config):
    from .experiment_config import make_plan, merge_budgets
    from .runtime_archive import archive_plan
    from .token_budget import estimate_budget
    plan = make_plan(config)
    settings = config.get("signals", {})
    protocol = settings.get("protocol", "fixed_temporal_sequence")
    if protocol not in PROTOCOLS:
        raise ValueError("Unknown capture protocol")
    rounds = plan["max_rounds_per_trajectory"]
    if protocol == "recorded_live_trace":
        if (len(plan["conditions"]) != 1 or len(plan["parameter_combinations"]) != 1 or plan["replicates"] != 1
                or len(config.get("random_seeds", [plan["random_seed"]])) != 1 or plan["batches"] != 1):
            raise ValueError("Recorded capture requires one source condition, parameter set, seed, batch and replicate")
        if plan["archiving"]["mode"] == "minimal":
            raise ValueError("Recorded capture requires full or signals_only archiving")
        _, _, coverage = _capture_coverage(config, plan)
        return {**plan, "execution_mode": "live", "phase": "capture",
                "coverage": coverage, "capture_protocol": protocol, "state_policy": "source_trajectory"}
    _, _, coverage = _capture_coverage(config, plan)
    traces = len(coverage["subject_ids"]) * len(plan["scenarios"])
    size = {"estimated_trajectories": traces, "max_rounds_per_trajectory": rounds}
    spec = config["provider"]
    models = ({name: item for name, item in spec["models"].items() if item.get("enabled", True)}
              if spec["provider_type"] == "multi" else {"default": spec})
    if any(model.get("context_mode", "task_only") != "task_only" for model in models.values()):
        raise ValueError("Predetermined signals require task-only Live prompts or an offline provider on fixed initial state")
    budgets = {name: estimate_budget(size, model, {**config.get("budget", {}), **model.get("token_budget", {}),
                                                  "expected_rounds": rounds}, protocol)
               for name, model in models.items()}
    compact = protocol == "constant_reference" and "execution_mode" in config
    records = traces * (1 if compact else rounds) * len(models)
    capture_archiving = archive_plan(config, records, sum(item["maximum_planned_requests"] for item in budgets.values()))
    concurrency = config.get("budget", {}).get("max_concurrency", 100 if "execution_mode" in config else 1)
    return {**plan, "execution_mode": "signal_bank_replay", "phase": "capture",
            "coverage": coverage, "capture_protocol": protocol, "state_policy": "fixed_initial_state_or_neutral_task_only",
            "capture_concurrency": {"global_limit": concurrency, "per_model": {
                name: min(concurrency, model.get("max_concurrency", model.get("concurrency", 20)))
                for name, model in models.items()}},
            "capture_archiving": capture_archiving,
            "expected_records": records, "capture_budget": {
                **merge_budgets(list(budgets.values())), "by_model": budgets}}


def capture(config, *, execute=False, allow_live=False, resume=False):
    from .token_budget import request_lock
    plan = signal_plan(config)
    if not execute or plan["requires_live"] and not allow_live:
        raise PermissionError("Capture requires --execute and Live providers additionally require --allow-live")
    settings = config.get("signals", {})
    if not settings.get("destination"):
        raise ValueError("Configure signals.destination")
    destination = Path(settings["destination"])
    protocol = plan["capture_protocol"]
    if plan["requires_live"]:
        from .research_providers import preflight_models
        if config["provider"]["provider_type"] != "multi":
            preflight_models(config)
        if not {"max_global_requests", "max_global_tokens"} <= config.get("budget", {}).keys():
            raise ValueError("Live capture requires global request and token limits")
    with request_lock(destination.with_suffix(destination.suffix + ".lock")):
        return _capture(config, plan, destination, protocol, execute, allow_live, resume)


def _capture(config, plan, destination, protocol, execute, allow_live, resume):
    from .experiment_runner import run_experiment
    from .experiment_config import PROJECT_ROOT
    from .token_budget import RequestLedger
    if protocol == "recorded_live_trace":
        if destination.exists():
            if resume:
                return inspect_bank(destination)
            raise FileExistsError("Signal Bank already exists. Use --resume")
        tracing = {**config, "logging": {**config.get("logging", {}), "save_trajectory": True,
                                        "counterfactual_extension": True}}
        if "execution_mode" in config:
            tracing["execution_mode"] = "live"
        result = run_experiment(tracing, execute=execute, allow_live=allow_live, resume=resume)
        if result.get("failed") or result.get("stop_reason"):
            return result
        return export_bank(plan["output_path"], destination, source_condition=plan["conditions"][0])
    from .runtime_archive import RequestArchive
    journal = destination.with_name(destination.stem + ".usage.jsonl")
    if journal.exists() and not resume:
        raise FileExistsError("Signal capture ledger already exists. Use --resume")
    coverage = _capture_coverage(config, plan)
    from .experiment_runner import atomic_json, scientific_config, _stops_run
    from .recovery import recovery_settings
    from .research_workers import run_jobs
    recovery = recovery_settings({**config, "execution_mode": plan["execution_mode"]} if "execution_mode" in config else config)
    parallel = "execution_mode" in config or config.get("budget", {}).get("max_concurrency", 1) > 1
    identity_path = destination.with_suffix(destination.suffix + ".run.json")
    identity = digest({"configuration": scientific_config(config), "coverage": plan["coverage"]})
    old = json.loads(identity_path.read_text(encoding="utf-8")) if identity_path.exists() else {}
    if old.get("identity", identity) != identity:
        raise ValueError("Capture input or generation protocol changed. Choose a new destination.")
    with RequestLedger(journal, config.get("budget"), run_id=old.get("run_id"), parallel=parallel,
                       isolate_unknown=recovery["unknown_request_policy"] == "skip_affected_trajectory",
                       unknown_threshold=recovery["max_consecutive_unknown_per_model"],
                       archive=RequestArchive(destination.parent, plan["archiving"]["mode"])) as ledger:
        ledger.recover_archived_requests()
        ledger.mark_interrupted_requests()
        ledger.unknown_policy = recovery["unknown_request_policy"]
        atomic_json(identity_path, {"run_id": ledger.run_id, "identity": identity})
        global_budget_stop = threading.Event()
        if config["provider"]["provider_type"] != "multi":
            return _capture_fixed(config, plan, destination, protocol, config["experiment"].get("model_label"),
                                  ledger, resume, allow_live, coverage, global_budget_stop)
        specs = [(name, {k: v for k, v in spec.items() if k != "enabled"})
                 for name, spec in config["provider"]["models"].items() if spec.get("enabled", True)]

        def model_capture(item):
            from .research_providers import preflight_models
            name, spec = item
            child = {**config, "provider": spec}
            try:
                preflight_models(child)
            except ValueError as exc:
                return {"stop_reason": "provider_failure", "reason": str(exc), "failed": 1}
            path = destination.with_name(f"{destination.stem}-{digest(name)[:12]}{destination.suffix}")
            return _capture_fixed(child, plan, path, protocol, name, ledger, resume, allow_live, coverage,
                                  global_budget_stop)

        models = {}
        for (name, _), result in run_jobs(specs, model_capture, len(specs) if parallel else 1, ledger.stop_event):
            models[name] = result
            if _stops_run(result.get("stop_reason"), result.get("budget_scope")):
                ledger.stop_event.set()
        reason = ("budget_exhausted" if global_budget_stop.is_set() else
                  next((item["stop_reason"] for item in models.values() if item.get("stop_reason")), None))
        usage = ledger.usage_snapshot()
        result = {"models": models, "execution_mode": "signal_bank_replay", "phase": "capture",
                  "stop_reason": reason, "failed": sum(item.get("failed", 0) for item in models.values()),
                  "request_count": usage.get("requests", 0), "failed_request_count": usage.get("failed", 0)}
        if global_budget_stop.is_set():
            result["budget_scope"] = "global"
        summary = destination.with_suffix(destination.suffix + ".budget")
        ledger.write_reports(summary, plan["capture_budget"], execution_mode="signal_bank_replay", phase="capture",
                             stop_reason=reason, budget_scope=result.get("budget_scope"))
        if reason is None and len(models) == len(specs):
            target = destination.with_suffix(destination.suffix + ".replay.json")
            replay = {}
            for name, spec in specs:
                item = models[name]
                bank_path = Path(item["bank"]).resolve()
                if bank_path.is_relative_to(PROJECT_ROOT):
                    bank_path = bank_path.relative_to(PROJECT_ROOT)
                replay[name] = {"provider_type": "replay", "path": str(bank_path),
                                "signal_source_id": item["signal_source_id"], "signal_trace_id": item["signal_trace_id"],
                                "expected_bank_sha256": item["bank_hash"]}
                if spec.get("model_id"):
                    replay[name]["expected_model_id"] = spec["model_id"]
            atomic_json(target, {"models": replay})
            result["replay_models_file"] = str(target)
        return result


def _capture_fixed(config, plan, destination, protocol, label, ledger, resume, allow_live, coverage, global_budget_stop):
    from dataclasses import replace
    from .config import SimulationConfig
    from .experiment_runner import _provider, atomic_json, initial_provider_state, scientific_config
    from .research_providers import set_request_context, SignalProviderError
    from .token_budget import BudgetExhausted, UnknownRequest
    if destination.exists() and not resume:
        raise FileExistsError("Signal Bank already exists. Use --resume")
    data, scenarios, manifest = coverage
    if manifest != plan["coverage"]:
        raise ValueError("Signal capture inputs changed after planning")
    subjects = data[data["subject_id"].astype(str).isin(manifest["subject_ids"])]
    sim = replace(SimulationConfig(), **config.get("simulation", {}))
    spec = config["provider"]
    if spec["provider_type"] == "replay":
        raise ValueError("Replay already provides reusable signals")
    source_spec = scientific_config(config)["provider"] if "execution_mode" in config else spec
    source = digest({"provider": source_spec, "label": label, "protocol": protocol})
    trace = digest({"source": source, "coverage": manifest,
                    "config": {key: value for key, value in scientific_config(config).items() if key != "signals"},
                    "prompt_version": "research_v2"})
    if resume and destination.exists():
        repair_incomplete_tail(destination)
    cached = read_bank(destination) if destination.exists() else {}
    if cached and any(key[3:] != (source, trace) for key in cached):
        previous = digest({"source": source, "coverage": manifest,
                           "config": {key: value for key, value in config.items() if key != "budget"},
                           "prompt_version": "research_v2"})
        if all(key[3:] == (source, previous) for key in cached):
            trace = previous
    if any(key[3:] != (source, trace) for key in cached):
        raise ValueError("Cannot resume with different signal capture inputs or generation settings")
    destination.parent.mkdir(parents=True, exist_ok=True)
    metadata = {"bank": str(destination), "run_id": ledger.run_id, "signal_source_id": source, "signal_trace_id": trace,
                "coverage_manifest": manifest,
                "capture_protocol": protocol, "state_policy": plan["state_policy"]}
    atomic_json(destination.with_suffix(destination.suffix + ".meta.json"), metadata)
    from .research_workers import run_jobs
    from .token_budget import ModelPaused, RunStopped
    horizon = plan["max_rounds_per_trajectory"]
    compact = protocol == "constant_reference" and "execution_mode" in config
    rounds = 1 if compact else horizon
    planned_records = len(subjects) * len(scenarios) * rounds
    budget_dir = destination.with_suffix(destination.suffix + ".budget")
    model = label or spec.get("model_label") or spec.get("model_id")
    workers = ledger.worker_count(spec, "signal_bank_replay") if ledger.parallel else 1
    local = threading.local()
    stop = None
    scope = None
    count = len(cached)
    failures = 0

    def stopping():
        return stop is not None or ledger.stop_event.is_set() or model in ledger.paused_models

    def capture_trace(item):
        scenario_id, scenario, row = item
        existing = getattr(local, "provider", None)
        if existing is None or existing[0] != scenario_id:
            local.provider = (scenario_id, _provider(config, scenario_id, scenario,
                replace(sim, signal_noise_enabled=False, ai_signal_scale=1.), allow_live, ledger))
        provider = local.provider[1]
        state = initial_provider_state(row, scenario, sim)
        subject = str(state["subject_id"])
        context = {"subject_id": subject, "scenario_id": scenario_id, "model_label": label,
                   "experiment": config["experiment"]["id"], "condition": protocol,
                   "execution_mode": "signal_bank_replay", "signal_trace_id": trace,
                   "task_hash": manifest["task_hashes"][scenario_id]}
        # Preserve cache keys of historical capture configurations.
        if "execution_mode" not in config:
            context.pop("execution_mode")
        set_request_context(provider, context)
        fixed = cached.get((subject, scenario_id, "1", source, trace))
        entries, reuses, error = [], [], None
        for round_t in range(1, rounds + 1):
            if stopping():
                break
            if (subject, scenario_id, str(round_t), source, trace) in cached:
                continue
            try:
                if protocol == "constant_reference" and fixed is not None:
                    entry = {**fixed, "round_t": round_t, "request_usage": [], "reused_from_round": 1}
                    reuses.append(({**context, "model_label": model, "model_family": spec.get("model_family"),
                                   "model_id": spec.get("model_id"), "round_t": round_t}, {}, "constant_reference"))
                else:
                    signal = provider.generate_ai_signals(state, round_t)
                    entry = bank_record(signal, subject_id=subject, scenario_id=scenario_id, round_t=round_t,
                        source_id=source, trace_id=trace, protocol=protocol, model_label=label,
                        captured_task_hash=manifest["task_hashes"][scenario_id])
                    if protocol == "constant_reference":
                        fixed = entry
                    if compact:
                        entry["constant_horizon"] = horizon
                entries.append(entry)
            except (BudgetExhausted, SignalProviderError, UnknownRequest, ModelPaused, RunStopped, KeyboardInterrupt) as exc:
                error = exc
                break
        ledger.note_reuses(reuses)
        return entries, error

    jobs = ((scenario_id, scenario, row) for scenario_id, scenario in scenarios.items()
            for _, row in subjects.iterrows())
    with (destination.open("a", encoding="utf-8", newline="\n") as handle,
          destination.with_suffix(destination.suffix + ".failures.jsonl").open("a", encoding="utf-8") as rejected):
        for (scenario_id, _, row), (entries, error) in run_jobs(
                jobs, capture_trace, workers, ledger.stop_event, should_stop=stopping):
            if entries:
                handle.writelines(canonical(entry) + "\n" for entry in entries)
                handle.flush()
                os.fsync(handle.fileno())
                count += len(entries)
            if error is None:
                continue
            if isinstance(error, BudgetExhausted):
                stop, scope = "budget_exhausted", error.scope
                if scope == "global":
                    global_budget_stop.set()
                    ledger.stop_event.set()
            elif isinstance(error, UnknownRequest):
                failures += 1
                if error.policy != "skip_affected_trajectory":
                    stop = "request_outcome_unknown"
            elif isinstance(error, SignalProviderError):
                failures += 1
            elif isinstance(error, ModelPaused):
                stop, scope = "model_paused", "model"
            elif isinstance(error, RunStopped) and global_budget_stop.is_set():
                stop, scope = "budget_exhausted", "global"
            else:
                stop = stop or ("interrupted" if isinstance(error, KeyboardInterrupt) else "user_cancelled")
                ledger.stop_event.set()
            _write_record(rejected, {"subject_id": str(row["subject_id"]), "scenario_id": scenario_id,
                                      "model_label": model, "error_type": type(error).__name__,
                                      "status_code": getattr(error, "status_code", None), "reason": str(error)})
    if model in ledger.paused_models and stop is None:
        stop, scope = "model_paused", "model"
    if count < planned_records and stop is None:
        if global_budget_stop.is_set():
            stop, scope = "budget_exhausted", "global"
        else:
            stop = "user_cancelled" if ledger.stop_event.is_set() else "incomplete_bank"
    result = {**metadata, "execution_mode": "signal_bank_replay", "phase": "capture",
              "stop_reason": stop, "budget_scope": scope, "failed": failures}
    if count:
        if stop is None:
            result.update(inspect_bank(destination))
        else:
            result["records"] = count
    atomic_json(destination.with_suffix(destination.suffix + ".meta.json"), result)
    atomic_json(destination.with_suffix(destination.suffix + ".checkpoint.json"),
                {**result, "completed_records": count, "pending_records": planned_records - count})
    ledger.write_reports(budget_dir, plan["capture_budget"], model_label=label, completed_records=count,
                         pending_records=planned_records - count, stop_reason=stop)
    return result


def export_bank(output, destination, *, source_condition=None):
    root = Path(output)
    paths = sorted(root.glob("**/trajectories/*.json"))
    if not paths:
        raise FileNotFoundError("No trajectory records found")
    destination = Path(destination)
    records = {}
    for path in paths:
        artifact = json.loads(path.read_text(encoding="utf-8"))
        job = artifact["job"]
        if artifact["status"] != "success" or not artifact.get("ai_reference_available", True) or (
                source_condition is not None and job["condition"] != source_condition):
            continue
        source = digest({"model_label": job.get("model_label"), "provider": artifact.get("configuration_hash")})
        trace = digest({key: job.get(key) for key in ("condition", "sampling_batch", "replicate_id",
                                                     "parameters", "random_seed")})
        signals = artifact.get("signals", artifact.get("signal_records", []))
        steps = artifact.get("trajectory", signals)
        for step, signal in zip(steps, signals, strict=True):
            if any(name in signal.get("llm_audit", {}) for name in ("signal_noise", "signal_scale", "confidence_override")) and (
                    "validated_signal" not in signal.get("llm_audit", {})):
                raise ValueError("Historical trace has artificial interventions without recoverable base signals")
            row = bank_record(signal, subject_id=job["subject_id"], scenario_id=job["scenario_id"],
                round_t=step["round_t"], source_id=source, trace_id=trace, protocol="recorded_live_trace",
                source_condition=job["condition"], model_label=job.get("model_label"),
                decision_round=artifact["result"]["decision_round"], extension=step.get("counterfactual_extension", False),
                captured_task_hash=job.get("task_hash"))
            key = record_key(row)
            if key in records:
                raise ValueError(f"Duplicate exported signal {key}")
            records[key] = row
    if not records:
        raise ValueError("No usable signal trajectories")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("x", encoding="utf-8") as handle:
        for row in records.values():
            _write_record(handle, row)
    return inspect_bank(destination)
