"""Plan and account for research API request attempts."""
from __future__ import annotations

import csv
import json
import math
import os
from pathlib import Path
import time
from contextlib import contextmanager

from .rate_limit import wait_for_rate_limit

FIELDS = ("input_tokens", "output_tokens", "reasoning_tokens", "cached_input_tokens", "total_tokens")
LIMITS = {"max_requests_per_model", "max_input_tokens_per_model", "max_output_tokens_per_model",
          "max_total_tokens_per_model", "max_global_requests", "max_global_tokens", "max_concurrency"}
COUNTS = {"expected_rounds", "estimated_input_tokens_per_round", "estimated_output_tokens_per_round", "retry_allowance"}
RATES = {"requests_per_minute", "input_price_per_million", "output_price_per_million"}


def validate_budget(settings):
    if not isinstance(settings, dict) or set(settings) - LIMITS - COUNTS - RATES - {"strict"}:
        raise ValueError("Invalid budget settings")
    for key in (LIMITS | COUNTS) & settings.keys():
        if type(settings[key]) is not int or settings[key] < (0 if key == "retry_allowance" else 1):
            raise ValueError(f"Invalid budget {key}")
    for key in RATES & settings.keys():
        value = settings[key]
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0 or key == "requests_per_minute" and not value:
            raise ValueError(f"Invalid budget {key}")
    if settings.get("max_concurrency", 1) != 1 or type(settings.get("strict", False)) is not bool:
        raise ValueError("Research requests are sequential and budget.strict must be boolean")


def estimate_budget(plan, spec, settings, protocol=None):
    split = spec.get("generation_mode") == "split_calls"
    calls = 3 if split else 1
    inputs = settings.get("estimated_input_tokens_per_round", 2200 if split else 800)
    outputs = settings.get("estimated_output_tokens_per_round", 300 if split else 200)
    retries = spec.get("max_retries", 2)
    allowance = min(retries, settings.get("retry_allowance", 0))
    count = plan["estimated_trajectories"]
    rounds = plan["max_rounds_per_trajectory"]
    expected = count * min(rounds, settings.get("expected_rounds", rounds))
    maximum = count * rounds
    live = spec["provider_type"] not in {"mock", "rule", "replay"}
    billable = (count if protocol == "constant_reference" else expected) * (1 + allowance) if live else 0
    bound = (count if protocol == "constant_reference" else maximum) * (1 + retries) if live else 0
    return {"expected_trajectories": count, "maximum_iterations": maximum, "expected_iterations": expected,
            "generation_mode": "split_calls" if split else "unified_call", "capture_protocol": protocol,
            "requests_per_round": calls if live else 0, "retry_allowance": allowance,
            "input_tokens_per_round": inputs, "output_tokens_per_round": outputs,
            "estimated_requests": billable * calls, "maximum_planned_requests": bound * calls,
            "estimated_input_tokens": billable * inputs, "estimated_output_tokens": billable * outputs,
            "estimated_total_tokens": billable * (inputs + outputs),
            "maximum_planned_token_estimate": bound * (inputs + outputs),
            "upper_estimate_basis": "Configured assumptions; actual usage may differ",
            "estimated_cost": billable * (inputs * settings["input_price_per_million"] +
                outputs * settings["output_price_per_million"]) / 1_000_000 if RATES - {"requests_per_minute"} <= settings.keys() else None}


def normalize_usage(raw, *, anthropic=False):
    values = raw or {}
    def count(value):
        return value if type(value) is int and value >= 0 else None

    if anthropic:
        base = count(values.get("input_tokens"))
        cached = count(values.get("cache_read_input_tokens"))
        created = count(values.get("cache_creation_input_tokens"))
        inputs = base + (cached or 0) + (created or 0) if base is not None else None
        output, reasoning, total = count(values.get("output_tokens")), None, None
        mapping = "anthropic_uncached_plus_cache_writes_and_reads"
    else:
        inputs, output, total = (count(values.get(key)) for key in ("prompt_tokens", "completion_tokens", "total_tokens"))
        cached = count((values.get("prompt_tokens_details") or {}).get("cached_tokens"))
        reasoning = count((values.get("completion_tokens_details") or {}).get("reasoning_tokens"))
        mapping = "openai_cached_and_reasoning_are_subsets"
    if total is None and inputs is not None and output is not None:
        total = inputs + output
    return dict(zip(FIELDS, (inputs, output, reasoning, cached, total)), raw_usage=raw,
                usage_mapping=mapping, usage_available=total is not None)


class BudgetExhausted(RuntimeError):
    pass


@contextmanager
def request_lock(path):
    """Prevent simultaneous writers to a run's request ledger, including on resume."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as handle:
        handle.seek(0)
        if os.name == "nt":
            import msvcrt
            try:
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as exc:
                raise ValueError("Another process is writing this run") from exc
        else:
            import fcntl
            try:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise ValueError("Another process is writing this run") from exc
        yield


class RequestLedger:
    def __init__(self, path=None, settings=None):
        self.path = Path(path) if path else None
        self.settings = settings or {}
        self.attempts = {}
        self.cache = {}
        if self.path and self.path.exists():
            with self.path.open(encoding="utf-8") as handle:
                for line in handle:
                    event = json.loads(line)
                    self.attempts[event["attempt"]] = event
                    self._index_signal(event)

    def _index_signal(self, event):
        if event.get("cache_key") and "accepted_signal" in event:
            self.cache[event["cache_key"]] = event

    def record(self, event):
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as handle:
                print(json.dumps(event, allow_nan=False), file=handle)
                handle.flush()
                os.fsync(handle.fileno())
        self.attempts[event["attempt"]] = event
        self._index_signal(event)

    def reserve(self, context, spec, signal_type, retry, *, input_floor=0):
        limits = self.settings
        rows = list(self.attempts.values())
        if limits.get("strict") and ("max_tokens" not in spec or any(not r["usage_available"] for r in rows)):
            raise BudgetExhausted("Strict budget requires a configured output cap and known usage for prior requests")
        split = spec.get("generation_mode") == "split_calls"
        divisor = 3 if split else 1
        inputs = max(input_floor, math.ceil(limits.get("estimated_input_tokens_per_round", 2200 if split else 800) / divisor))
        outputs = spec.get("max_tokens", math.ceil(limits.get("estimated_output_tokens_per_round", 300 if split else 200) / divisor))
        model = context.get("model_label") or spec["model_id"]
        model_rows = [row for row in rows if row["model_label"] == model]
        reserved = {"input_tokens": inputs, "output_tokens": outputs, "total_tokens": inputs + outputs}
        for limit, used in (("max_global_requests", len(rows)), ("max_requests_per_model", len(model_rows))):
            if limit in limits and used >= limits[limit]:
                raise BudgetExhausted(limit)
        for limit, field, group in (("max_global_tokens", "total_tokens", rows),
                ("max_input_tokens_per_model", "input_tokens", model_rows),
                ("max_output_tokens_per_model", "output_tokens", model_rows),
                ("max_total_tokens_per_model", "total_tokens", model_rows)):
            if limit in limits and (any(row[field] is None for row in group) or
                    reserved[field] + sum(row[field] for row in group) > limits[limit]):
                raise BudgetExhausted(limit)
        wait_for_rate_limit("research_global_budget", limits.get("requests_per_minute"))
        event = {**context, "attempt": len(rows) + 1, "model_label": model, "model_id": spec["model_id"],
                 "signal_type": signal_type, "retry_count": int(retry > 0), "request_count": 1,
                 "status": "pending", "reservation": reserved, **normalize_usage(None)}
        self.record(event)
        return event, time.monotonic()

    def complete(self, reservation, usage, error=None, accepted_signal=None):
        event, started = reservation
        result = {**event, **usage, "status": "failed" if error else "success",
                  "error_type": type(error).__name__ if error else None,
                  "http_status": getattr(error, "status_code", None),
                  "request_latency": time.monotonic() - started, "failed_request_count": int(error is not None)}
        if accepted_signal is not None:
            result["accepted_signal"] = accepted_signal
        self.record(result)
        return result

    def write_reports(self, output, plan, **checkpoint):
        from .experiment_runner import atomic_json
        from .research_data import digest
        output = Path(output)
        rows = list(self.attempts.values())
        def aggregate(events):
            groups = {}
            rounds = {}
            for row in events:
                if row["total_tokens"] is not None:
                    trajectory = digest({key: row.get(key) for key in ("model_label", "subject_id", "scenario_id",
                        "sampling_batch", "replicate_id", "random_seed", "condition", "parameters")})
                    groups[trajectory] = groups.get(trajectory, 0) + row["total_tokens"]
                    round_key = (trajectory, row.get("round_t"))
                    rounds[round_key] = rounds.get(round_key, 0) + row["total_tokens"]
            sums = {field: [row[field] for row in events if row[field] is not None] for field in FIELDS}
            ordered = sorted(rounds.values())
            return {**{field: sum(items) if items else None for field, items in sums.items()},
                    "request_count": len(events), "retry_count": sum(row["retry_count"] for row in events),
                    "failed_request_count": sum(row["status"] == "failed" for row in events),
                    "unknown_usage_requests": sum(not row["usage_available"] for row in events),
                    "mean_known_tokens_per_trajectory": sum(groups.values()) / len(groups) if groups else None,
                    "mean_known_tokens_per_round": sum(ordered) / len(ordered) if ordered else None,
                    **{f"known_round_tokens_p{p}": ordered[math.ceil(len(ordered) * p / 100) - 1] if ordered else None
                       for p in (50, 90, 95)}}
        atomic_json(output / "budget_plan.json", plan)
        atomic_json(output / "budget_actual.json", {**aggregate(rows), **checkpoint,
                    "unknown_usage_affects_remaining_budget": any(not row["usage_available"] for row in rows),
                    "external_requests_attempted": bool(rows), "limits": self.settings})
        for label, key in (("model", "model_label"), ("experiment", "experiment"), ("condition", "condition"),
                           ("signal_type", "signal_type"), ("failure", "error_type")):
            grouped = {}
            for row in rows:
                if row.get(key) is not None:
                    grouped.setdefault(row[key], []).append(row)
            name = "request_failure_summary.csv" if label == "failure" else f"token_usage_by_{label}.csv"
            with (output / name).open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=[key, *aggregate([])])
                writer.writeheader()
                writer.writerows({key: value, **aggregate(group)} for value, group in grouped.items())
