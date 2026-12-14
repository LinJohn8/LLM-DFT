"""Deduplicated request usage and offline reports."""
from __future__ import annotations

import csv
from collections import Counter
from datetime import date
import json
import math
from pathlib import Path

from .research_data import digest
from .token_budget import FIELDS


def totals(rows, reuse=()):
    fields = Counter()
    seen = set()
    status = Counter()
    rounds, trajectories = Counter(), Counter()
    latencies, local_rates = [], []
    costs = Counter()
    costed = 0
    for row in rows:
        status[row["status"]] += 1
        status["retries"] += row.get("retry_count", 0)
        status["unknown"] += not row.get("usage_available")
        status["schema_accepted"] += row.get("validation_status") in {"accepted", "repaired"}
        status["repaired"] += row.get("validation_status") == "repaired"
        status["invalid_json"] += row.get("error_type") == "invalid_json"
        latency = row.get("request_latency_ms")
        if latency is not None:
            latencies.append(latency)
        if row.get("deployment_mode") == "local" and row.get("output_tokens") is not None and latency:
            local_rates.append(row["output_tokens"] * 1000 / latency)
        for field in FIELDS:
            if row.get(field) is not None and not row.get("usage_is_estimated"):
                seen.add(field)
                fields[field] += row[field]
        value = row.get("total_tokens")
        if value is None:
            continue
        if row.get("usage_is_estimated"):
            fields["estimated"] += value
            continue
        fields["local" if row.get("deployment_mode") == "local" else "cloud"] += value
        cost = estimated_cost(row)
        if cost is not None:
            costs[row["pricing"].get("currency", "unspecified")] += cost
            costed += 1
        key = (row.get("run_id"), row.get("experiment_id", row.get("experiment")), row.get("model_label"),
               row.get("scenario_id"), row.get("subject_id"), row.get("condition"), row.get("sampling_batch"),
               row.get("random_seed"), row.get("replicate_id"), digest(row.get("parameters")))
        trajectories[key] += value
        rounds[(*key, row.get("round_t"))] += value
        status["known"] += 1
    ordered = sorted(rounds.values())
    replay = [row for row in reuse if row["reuse_kind"] == "replay"]
    historical = {row["source_request_id"]: row["historical_tokens"] for row in replay
                  if row.get("source_request_id") and row.get("historical_tokens") is not None}
    return {**{key: fields[key] if key in seen else None for key in FIELDS},
        "request_count": len(rows), "successful_requests": status["success"],
        "failed_request_count": status["failed"], "pending_requests": status["pending"],
        "request_outcome_unknown": status["request_outcome_unknown"],
        "retry_count": status["retries"], "unknown_usage_requests": status["unknown"],
        "new_cloud_api_tokens": fields["cloud"], "new_local_inference_tokens": fields["local"],
        "estimated_tokens": fields["estimated"], "historical_replayed_tokens": sum(historical.values()),
        "replay_reuse_count": len(replay),
        "cached_response_reuse": sum(row["reuse_kind"] == "cached_response_reuse" for row in reuse),
        "constant_reference_reuse": sum(row["reuse_kind"] == "constant_reference" for row in reuse),
        "validated_requests": status["schema_accepted"], "repaired_requests": status["repaired"],
        "invalid_json_requests": status["invalid_json"],
        "invalid_json_share_of_completed_attempts": status["invalid_json"] / len(latencies) if latencies else None,
        "validation_success_share_of_completed_attempts": status["schema_accepted"] / len(latencies) if latencies else None,
        "repair_share_of_validated_attempts": status["repaired"] / status["schema_accepted"] if status["schema_accepted"] else None,
        "mean_round_trip_ms": sum(latencies) / len(latencies) if latencies else None,
        "mean_local_output_tokens_per_wall_second": sum(local_rates) / len(local_rates) if local_rates else None,
        "estimated_cloud_cost_by_currency": dict(costs), "costed_requests": costed,
        "mean_known_tokens_per_request": fields["total_tokens"] / status["known"] if status["known"] else None,
        "mean_known_tokens_per_round": sum(ordered) / len(ordered) if ordered else None,
        "mean_known_tokens_per_trajectory": sum(trajectories.values()) / len(trajectories) if trajectories else None,
        **{f"known_round_tokens_p{p}": ordered[math.ceil(len(ordered) * p / 100) - 1] if ordered else None for p in (50, 90, 95, 99)}}


def estimated_cost(row):
    pricing = row.get("pricing", {})
    if row.get("deployment_mode") == "local" or row.get("usage_is_estimated") or not row.get("usage_available"):
        return None
    inputs, outputs = row.get("input_tokens"), row.get("output_tokens")
    if inputs is None or outputs is None or not {"input_price_per_million", "output_price_per_million"} <= pricing.keys():
        return None
    cost = inputs * pricing["input_price_per_million"] + outputs * pricing["output_price_per_million"]
    for token_field, rate_field, base_field, total in (
            ("cached_input_tokens", "cached_input_price_per_million", "input_price_per_million", inputs),
            ("reasoning_tokens", "reasoning_price_per_million", "output_price_per_million", outputs),
            ("cache_creation_tokens", "cache_creation_price_per_million", "input_price_per_million", inputs)):
        if rate_field in pricing:
            value = row.get(token_field)
            if value is None or value > total:
                return None
            cost += value * (pricing[rate_field] - pricing[base_field])
    return cost / 1_000_000


def _csv(path, rows, fields):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_usage_reports(output, rows, reuse=()):
    from .experiment_runner import atomic_json
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    total = totals(rows, reuse)
    atomic_json(output / "token_usage_total.json", total)
    for label, key in (("model", "model_label"), ("experiment", "experiment_id"),
                       ("model_family", "model_family"), ("deployment", "deployment_mode"),
                       ("condition", "condition"), ("signal_type", "signal_type"),
                       ("generation_mode", "generation_mode"), ("subject", "subject_id"), ("round", "round_t"),
                       ("error", "error_type")):
        def group_items(items):
            grouped = {}
            for row in items:
                value = row.get(key, row.get("experiment") if key == "experiment_id" else None)
                if value is not None:
                    grouped.setdefault(value, []).append(row)
            return grouped
        grouped, reused = group_items(rows), group_items(reuse)
        name = "request_failure_summary.csv" if label == "error" else f"token_usage_by_{label}.csv"
        _csv(output / name, ({key: value, **totals(grouped.get(value, []), reused.get(value, []))}
                             for value in dict.fromkeys([*grouped, *reused])), [key, *total])
    usage_fields = ["request_id", "run_id", "model_label", "experiment_id", "condition", "round_t",
                    "status", "error_type", "request_timestamp", *FIELDS]
    _csv(output / "token_usage_unknown.csv", (row for row in rows if not row.get("usage_available")), usage_fields)
    _csv(output / "token_usage_failures.csv", (row for row in rows if row["status"] == "failed"), usage_fields)
    with (output / "token_usage_by_request.jsonl").open("w", encoding="utf-8") as handle:
        for row in rows:
            print(json.dumps({key: value for key, value in row.items() if key != "accepted_signal"}, ensure_ascii=False), file=handle)
    lines = ["# Token usage", "", "New usage sums provider-reported totals once per request. Cache and reasoning details are subsets where documented.",
             "Unknown or pending request usage is excluded from known totals. Historical Replay is reported separately.", "",
             "| Metric | Value |", "| --- | ---: |"]
    lines.extend(f"| {key} | {value if value is not None else 'unavailable'} |" for key, value in total.items())
    (output / "token_usage_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return total


def read_request_events(root):
    rows, reuse = {}, {}
    for path in root.rglob("*.jsonl"):
        if path.name != "request_usage.jsonl" and not path.name.endswith(".usage.jsonl"):
            continue
        with path.open("rb") as handle:
            for line in handle:
                try:
                    event = json.loads(line)
                except ValueError:
                    if not line.endswith(b"\n"):
                        break
                    raise
                if "reuse_id" in event:
                    reuse[event["reuse_id"]] = event
                    continue
                request = event.get("request_id")
                if not request:
                    identity = {key: event.get(key) for key in ("attempt", "model_id", "model_label", "experiment",
                        "subject_id", "scenario_id", "condition", "round_t", "prompt_hash", "cache_key")}
                    request = "legacy-" + digest(identity)
                    event["request_id"] = request
                previous = rows.get(request)
                priority = {"reserved": 0, "pending": 1, "request_outcome_unknown": 2, "success": 3, "failed": 3}
                if previous is None or priority.get(event["status"], 3) > priority.get(previous["status"], 3):
                    rows[request] = event
    return {key: row for key, row in rows.items() if row["status"] != "reserved"}, reuse


def summarize_usage(root, destination, *, model=None, experiment=None, start=None, end=None):
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(root)
    start = date.fromisoformat(start).isoformat() if start else None
    end = date.fromisoformat(end).isoformat() if end else None
    if start and end and end < start:
        raise ValueError("Usage end date precedes start date")
    rows, reuse = read_request_events(root)
    def include(row):
        timestamp = row.get("request_timestamp", "")[:10]
        return (model is None or model in {row.get("model_label"), row.get("model_family"), row.get("model_id")}) and (
            experiment is None or row.get("experiment_id", row.get("experiment")) == experiment) and (
            not start or timestamp and timestamp >= start) and (not end or timestamp and timestamp <= end)
    return write_usage_reports(destination, [row for row in rows.values() if include(row)],
                               [row for row in reuse.values() if include(row)])
