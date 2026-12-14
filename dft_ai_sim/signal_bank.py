"""Capture, validate and export subject-indexed signals before artificial interventions."""
from __future__ import annotations

import json
import os
from pathlib import Path

from .research_data import canonical, digest
from .research_providers import SIGNAL_KEYS, validate_payload

PROTOCOLS = {"constant_reference", "fixed_temporal_sequence", "recorded_live_trace"}


def record_key(record):
    return tuple(str(record[key]) for key in ("subject_id", "scenario_id", "round_t", "signal_source_id", "signal_trace_id"))


def read_bank(path):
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
                if any(field not in record for field in ("provider_type", "model_id", "model_label",
                        "source_condition", "context_mode", "prompt_hash", "generation_mode",
                        "generation_settings", "original_signal", "validated_signal", "signal_hash",
                        "request_usage", "generation_status", "state_source")):
                    raise ValueError(f"Incomplete signal bank record on line {line_number}")
                if digest(record["validated_signal"]) != record["signal_hash"]:
                    raise ValueError(f"Validated signal differs on line {line_number}")
                if "original_signal_hash" in record and digest(record["original_signal"]) != record["original_signal_hash"]:
                    raise ValueError(f"Original signal hash mismatch on line {line_number}")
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
        group["last_recorded"] = max(int(time), group.get("last_recorded", 0))
    coverage = []
    for (source, trace, subject, scenario), group in sorted(sequences.items()):
        rounds = group["rounds"]
        missing = sorted(set(range(1, group["last_recorded"] + 1)) - set(rounds))
        coverage.append({"signal_source_id": source, "signal_trace_id": trace, "subject_id": subject,
                         "scenario_id": scenario, "first_round": min(rounds, default=None), "last_round": max(rounds, default=0),
                         "missing_rounds": missing, "model_id": group["identity"][0]})
    return {"bank_hash": file_hash(path), "records": len(records), "sequences": len(sequences), "coverage": coverage}


def require_coverage(records, spec, subjects, scenario_id, scenario, rounds):
    missing = []
    for subject in subjects:
        for round_t in range(1, rounds + 1):
            key = (str(subject), scenario_id, str(round_t), str(spec["signal_source_id"]), str(spec["signal_trace_id"]))
            row = records.get(key)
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
        return {**plan, "coverage": coverage, "capture_protocol": protocol, "state_policy": "source_trajectory"}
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
    records = traces * rounds * len(models)
    capture_archiving = archive_plan(config, records, sum(item["maximum_planned_requests"] for item in budgets.values()))
    return {**plan, "coverage": coverage, "capture_protocol": protocol, "state_policy": "fixed_initial_state_or_neutral_task_only",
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
        preflight_models(config)
        if not {"max_global_requests", "max_global_tokens"} <= config.get("budget", {}).keys():
            raise ValueError("Live capture requires global request and token limits")
    with request_lock(destination.with_suffix(destination.suffix + ".lock")):
        return _capture(config, plan, destination, protocol, execute, allow_live, resume)


def _capture(config, plan, destination, protocol, execute, allow_live, resume):
    from .experiment_runner import run_experiment
    from .token_budget import RequestLedger
    if protocol == "recorded_live_trace":
        if destination.exists():
            if resume:
                return inspect_bank(destination)
            raise FileExistsError("Signal Bank already exists. Use --resume")
        tracing = {**config, "logging": {**config.get("logging", {}), "save_trajectory": True,
                                        "counterfactual_extension": True}}
        result = run_experiment(tracing, execute=execute, allow_live=allow_live, resume=resume)
        if result.get("failed") or result.get("stop_reason"):
            return result
        return export_bank(plan["output_path"], destination, source_condition=plan["conditions"][0])
    from .runtime_archive import RequestArchive
    journal = destination.with_name(destination.stem + ".usage.jsonl")
    if journal.exists() and not resume:
        raise FileExistsError("Signal capture ledger already exists. Use --resume")
    coverage = _capture_coverage(config, plan)
    with RequestLedger(journal, config.get("budget"),
                       archive=RequestArchive(destination.parent, plan["archiving"]["mode"])) as ledger:
        ledger.recover_archived_requests()
        from .recovery import recovery_settings
        ledger.mark_interrupted_requests()
        ledger.unknown_policy = recovery_settings(config)["unknown_request_policy"]
        from .experiment_runner import atomic_json
        identity_path = destination.with_suffix(destination.suffix + ".run.json")
        if not identity_path.exists():
            atomic_json(identity_path, {"run_id": ledger.run_id})
        elif not ledger.attempts:
            ledger.run_id = json.loads(identity_path.read_text(encoding="utf-8"))["run_id"]
        if config["provider"]["provider_type"] != "multi":
            return _capture_fixed(config, plan, destination, protocol, config["experiment"].get("model_label"),
                                  ledger, resume, allow_live, coverage)
        models = {}
        for name, spec in config["provider"]["models"].items():
            if spec.get("enabled", True):
                path = destination.with_name(f"{destination.stem}-{digest(name)[:12]}{destination.suffix}")
                models[name] = _capture_fixed({**config, "provider": {k: v for k, v in spec.items() if k != "enabled"}},
                    plan, path, protocol, name, ledger, resume, allow_live, coverage)
                if models[name].get("budget_scope") == "global" or models[name].get("stop_reason") in {"request_outcome_unknown", "interrupted"}:
                    break
        ledger.write_reports(destination.with_suffix(destination.suffix + ".budget"), plan["capture_budget"])
        return {"models": models, "stop_reason": next((item["stop_reason"] for item in models.values()
                if item.get("stop_reason")), None)}


def _capture_fixed(config, plan, destination, protocol, label, ledger, resume, allow_live, coverage):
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
    source = digest({"provider": spec, "label": label, "protocol": protocol})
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
    planned_records = len(subjects) * len(scenarios) * plan["max_rounds_per_trajectory"]
    budget_dir = destination.with_suffix(destination.suffix + ".budget")
    try:
        with destination.open("a", encoding="utf-8") as handle:
            for scenario_id, scenario in scenarios.items():
                provider = _provider(config, scenario_id, scenario, replace(sim, signal_noise_enabled=False,
                                     ai_signal_scale=1.), allow_live, ledger)
                for _, row in subjects.iterrows():
                    state = initial_provider_state(row, scenario, sim)
                    subject = state["subject_id"]
                    set_request_context(provider, {"subject_id": subject, "scenario_id": scenario_id,
                        "model_label": label, "experiment": config["experiment"]["id"], "condition": protocol,
                        "signal_trace_id": trace, "task_hash": manifest["task_hashes"][scenario_id]})
                    fixed = cached.get((subject, scenario_id, "1", source, trace))
                    for round_t in range(1, plan["max_rounds_per_trajectory"] + 1):
                        if (subject, scenario_id, str(round_t), source, trace) in cached:
                            continue
                        if protocol == "constant_reference" and fixed is not None:
                            entry = {**fixed, "round_t": round_t, "request_usage": [], "reused_from_round": 1}
                            ledger.note_reuse({"model_label": label or spec.get("model_label") or spec.get("model_id"),
                                "model_family": spec.get("model_family"), "model_id": spec.get("model_id"),
                                "experiment_id": config["experiment"]["id"], "scenario_id": scenario_id,
                                "subject_id": subject, "round_t": round_t, "signal_trace_id": trace,
                                "condition": protocol}, {}, "constant_reference")
                        else:
                            signal = provider.generate_ai_signals(state, round_t)
                            entry = bank_record(signal, subject_id=subject, scenario_id=scenario_id, round_t=round_t,
                                source_id=source, trace_id=trace, protocol=protocol, model_label=label,
                                captured_task_hash=task_hash(scenario))
                            if protocol == "constant_reference":
                                fixed = entry
                        _write_record(handle, entry)
    except (BudgetExhausted, SignalProviderError, UnknownRequest, KeyboardInterrupt) as exc:
        reason = ("budget_exhausted" if isinstance(exc, BudgetExhausted) else "request_outcome_unknown"
                  if isinstance(exc, UnknownRequest) else "interrupted" if isinstance(exc, KeyboardInterrupt) else "provider_failure")
        count = len(read_bank(destination))
        atomic_json(destination.with_suffix(destination.suffix + ".checkpoint.json"),
                    {**metadata, "stop_reason": reason, "reason": str(exc),
                     "completed_records": count, "pending_records": planned_records - count, "attempts": len(ledger.attempts)})
        ledger.write_reports(budget_dir, plan["capture_budget"], completed_records=count, model_label=label,
                             pending_records=planned_records - count, stop_reason=reason)
        return {**metadata, "stop_reason": reason, "budget_scope": getattr(exc, "scope", None),
                "reason": str(exc), "failed": int(reason == "provider_failure")}
    result = {**metadata, **inspect_bank(destination)}
    atomic_json(destination.with_suffix(destination.suffix + ".meta.json"), result)
    atomic_json(destination.with_suffix(destination.suffix + ".checkpoint.json"),
                {**metadata, "completed_records": result["records"], "pending_records": 0, "stop_reason": None})
    ledger.write_reports(budget_dir, plan["capture_budget"], model_label=label, completed_records=result["records"], pending_records=0)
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
