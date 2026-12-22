"""Plan and account for research API request attempts."""
from __future__ import annotations

import csv
from concurrent.futures import Future
import json
import math
import os
from pathlib import Path
from queue import Empty, Queue
import threading
import time
from contextlib import contextmanager
from collections import Counter, defaultdict
from datetime import datetime, timezone
from uuid import uuid4

FIELDS = ("input_tokens", "output_tokens", "reasoning_tokens", "cached_input_tokens", "total_tokens",
          "cache_creation_tokens")
LIMITS = {"max_requests_per_model", "max_input_tokens_per_model", "max_output_tokens_per_model",
          "max_total_tokens_per_model", "max_global_requests", "max_global_tokens", "max_concurrency"}
COUNTS = {"expected_rounds", "estimated_input_tokens_per_round", "estimated_output_tokens_per_round", "retry_allowance"}
RATES = {"requests_per_minute", "input_price_per_million", "output_price_per_million",
         "cached_input_price_per_million", "reasoning_price_per_million", "cache_creation_price_per_million"}


def synchronized(method):
    def wrapper(self, *args, **kwargs):
        with self._lock:
            return method(self, *args, **kwargs)
    return wrapper


def validate_budget(settings):
    if not isinstance(settings, dict) or set(settings) - LIMITS - COUNTS - RATES - {"strict", "currency"}:
        raise ValueError("Invalid budget settings")
    if "currency" in settings and (not isinstance(settings["currency"], str) or not settings["currency"].strip()):
        raise ValueError("budget.currency must be a nonempty string")
    for key in (LIMITS | COUNTS) & settings.keys():
        if type(settings[key]) is not int or settings[key] < (0 if key == "retry_allowance" else 1):
            raise ValueError(f"Invalid budget {key}")
    for key in RATES & settings.keys():
        value = settings[key]
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0 or key == "requests_per_minute" and not value:
            raise ValueError(f"Invalid budget {key}")
    if settings.get("max_concurrency", 1) > 100 or type(settings.get("strict", False)) is not bool:
        raise ValueError("budget.max_concurrency must be at most 100 and budget.strict must be boolean")


def estimate_budget(plan, spec, settings, protocol=None):
    split = spec.get("generation_mode") == "split_calls"
    calls = 3 if split else 1
    inputs = settings.get("estimated_input_tokens_per_round", 2200 if split else 800)
    outputs = settings.get("estimated_output_tokens_per_round", 300 if split else 200)
    retries = spec.get("max_retries", 2) + spec.get("format_retries", 0)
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
                outputs * settings["output_price_per_million"]) / 1_000_000
                if {"input_price_per_million", "output_price_per_million"} <= settings.keys() else None,
            "currency": settings.get("currency")}


def normalize_usage(raw, *, anthropic=False, source="provider"):
    values = raw or {}
    def count(value):
        return value if type(value) is int and value >= 0 else None

    created = None
    if anthropic:
        base = count(values.get("input_tokens"))
        cached = count(values.get("cache_read_input_tokens"))
        created = count(values.get("cache_creation_input_tokens"))
        inputs = base + (cached or 0) + (created or 0) if base is not None else None
        output = count(values.get("output_tokens"))
        reasoning = count((values.get("output_tokens_details") or {}).get("thinking_tokens"))
        total = None
        mapping = "anthropic_uncached_plus_cache_writes_and_reads"
    else:
        inputs, output, total = (count(values.get(key)) for key in ("prompt_tokens", "completion_tokens", "total_tokens"))
        cached = count((values.get("prompt_tokens_details") or {}).get("cached_tokens"))
        created = count((values.get("prompt_tokens_details") or {}).get("cache_creation_tokens"))
        if cached is None:
            cached = count(values.get("prompt_cache_hit_tokens"))
        reasoning = count((values.get("completion_tokens_details") or {}).get("reasoning_tokens"))
        mapping = "openai_cached_and_reasoning_are_subsets"
    if total is None and inputs is not None and output is not None:
        total = inputs + output
    return dict(zip(FIELDS, (inputs, output, reasoning, cached, total, created)), raw_usage=raw,
                usage_mapping=mapping, usage_available=total is not None, usage_is_estimated=False,
                usage_source=source if raw else "unavailable")


class BudgetExhausted(RuntimeError):
    def __init__(self, reason, scope="global"):
        super().__init__(reason)
        self.scope = scope


class UnknownRequest(RuntimeError):
    def __init__(self, request_id, policy):
        super().__init__(f"Request outcome unknown: {request_id} ({policy})")
        self.policy = policy


class ModelPaused(RuntimeError):
    pass


class RunStopped(RuntimeError):
    pass


def utc_timestamp():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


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
    def __init__(self, path=None, settings=None, *, run_id=None, archive=None, sync=True,
                 parallel=False, isolate_unknown=False, unknown_threshold=5):
        self.path = Path(path) if path else None
        self.settings = settings or {}
        self.run_id = run_id or uuid4().hex
        self.archive = archive
        self.sync = sync
        self.attempts = {}
        self.cache = {}
        self.reuse = {}
        self.unknown_by_key = {}
        self.unknown_policy = "stop_and_review"
        self.totals = Counter()
        self.by_model = defaultdict(Counter)
        self.by_experiment = defaultdict(Counter)
        self._next_attempt = 1
        self._handle = None
        self._lock = threading.RLock()
        self._changed = threading.Condition(self._lock)
        self.stop_event = threading.Event()
        self.parallel = parallel
        self.isolate_unknown = isolate_unknown
        self.unknown_threshold = unknown_threshold
        self.unknown_streak = Counter()
        self.paused_models = set()
        self._next_progress = {}
        self._progress_locks = defaultdict(threading.Lock)
        self.request_slots = threading.BoundedSemaphore(self.settings.get("max_concurrency", 100 if parallel else 1))
        self._writes = Queue()
        self._writer = None
        if self.path and self.path.exists():
            self._restore()
            for event in tuple(self.attempts.values()):
                if event["status"] == "reserved":
                    self._update(event, -1)
                    del self.attempts[event["attempt"]]

    def worker_count(self, spec, mode):
        return min(self.settings.get("max_concurrency", 100 if self.parallel else 1),
                   spec.get("max_concurrency", spec.get("concurrency", 20 if mode == "signal_bank_replay" else 1)))

    @synchronized
    def finish_job(self):
        self.completed_jobs += 1

    @synchronized
    def usage_snapshot(self):
        return dict(self.totals)

    def write_progress(self, output, state):
        from .experiment_runner import atomic_json
        if not self.parallel:
            atomic_json(self.progress_root / "progress.json", state)
            return
        now = time.monotonic()
        with self._lock:
            if state["status"] in {"running", "completed"} and now < self._next_progress.get(output, 0):
                return
            self._next_progress[output] = now + 1
            writer = self._progress_locks[output]
        with writer:
            atomic_json(output / "progress.json", state)

    def __enter__(self):
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._handle = self.path.open("a", encoding="utf-8", newline="\n")
            if self.parallel:
                self._writer = threading.Thread(target=self._write_batches, name="dft-ledger")
                self._writer.start()
        return self

    def recover_archived_requests(self):
        if self.archive is None:
            return
        for event in list(self.attempts.values()):
            if event["status"] == "pending" and (completed := self.archive.recover(event)) is not None:
                self.record(completed)

    def mark_interrupted_requests(self):
        for event in list(self.attempts.values()):
            if event["status"] == "pending":
                self.record({**event, "status": "request_outcome_unknown",
                             "request_status": "request_outcome_unknown"})

    def __exit__(self, *_):
        if self._writer is not None:
            self._writes.put(None)
            self._writer.join()
            self._writer = None
        if self._handle is not None:
            self._handle.close()
            self._handle = None

    def _restore(self):
        with self.path.open("r+b") as handle:
            while line := handle.readline():
                try:
                    event = json.loads(line)
                except (ValueError, UnicodeError):
                    if line.endswith(b"\n") or handle.read(1):
                        raise ValueError("Invalid request journal event") from None
                    handle.truncate(handle.tell() - len(line))
                    break
                if not line.endswith(b"\n"):
                    handle.write(b"\n")
                if event.get("run_id"):
                    self.run_id = event["run_id"]
                self._remember(event)

    def _update(self, event, sign):
        status = event["status"]
        if status == "reserved" and not self.parallel:
            return
        for totals in (self.totals, self.by_model[event["model_label"]],
                       self.by_experiment[event.get("experiment_id", event.get("experiment"))]):
            if status in {"reserved", "pending"}:
                for field, value in event.get("reservation", {}).items():
                    totals["reserved_" + field] += sign * value
                totals["in_flight"] += sign
                if status == "reserved":
                    totals["reserved"] += sign
                    continue
            totals["requests"] += sign
            totals[status] += sign
            if status == "pending":
                continue
            totals["unknown_usage"] += sign * (not event.get("usage_available", False))
            for field in FIELDS:
                value = event.get(field)
                if value is None:
                    if self.isolate_unknown and field in event.get("reservation", {}):
                        totals["estimated_unknown_" + field] += sign * event["reservation"][field]
                    else:
                        totals["unknown_" + field] += sign
                else:
                    totals[field] += sign * value

    def _remember(self, event):
        if "reuse_id" in event:
            self.reuse[event["reuse_id"]] = event
            return
        attempt = event["attempt"]
        previous = self.attempts.get(attempt)
        if previous is not None:
            self._update(previous, -1)
        self.attempts[attempt] = event
        self._update(event, 1)
        self._next_attempt = max(self._next_attempt, attempt + 1)
        self._index_signal(event)
        if event.get("cache_key") and event["status"] == "request_outcome_unknown":
            self.unknown_by_key[event["cache_key"]] = event["request_id"]

    def note_reuse(self, context, source, kind):
        self.note_reuses(((context, source, kind),))

    def note_reuses(self, entries):
        from .research_data import digest
        with self._lock:
            events = []
            for context, source, kind in entries:
                identity = {**context, "run_id": self.run_id, "source_request_id": source.get("request_id"),
                            "reuse_kind": kind}
                reuse_id = digest(identity)
                if reuse_id not in self.reuse:
                    event = {**identity, "reuse_id": reuse_id, "request_count": 0,
                             "historical_tokens": source.get("total_tokens"), "request_timestamp": utc_timestamp()}
                    self._remember(event)
                    events.append(event)
            pending = self._persist(events)
        if pending:
            pending.result()

    def _index_signal(self, event):
        if event.get("cache_key") and "accepted_signal" in event:
            self.cache[event["cache_key"]] = event

    def record(self, event):
        with self._lock:
            pending = self._persist([event])
            self._remember(event)
            if self.isolate_unknown and event.get("response_timestamp") and "attempt" in event:
                model = event["model_label"]
                if event["status"] == "request_outcome_unknown":
                    self.unknown_streak[model] += 1
                    if self.unknown_streak[model] >= self.unknown_threshold:
                        self.paused_models.add(model)
                else:
                    self.unknown_streak[model] = 0
            self._changed.notify_all()
        if pending:
            pending.result()

    def _persist(self, events):
        if not self.path or not events:
            return None
        lines = "".join(json.dumps(event, allow_nan=False) + "\n" for event in events)
        if self._writer is not None:
            pending = Future()
            self._writes.put((lines, pending))
            return pending
        if self._handle is None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8", newline="\n") as handle:
                self._flush(handle, lines)
        else:
            self._flush(self._handle, lines)
        return None

    def _flush(self, handle, lines):
        handle.write(lines)
        handle.flush()
        if self.sync:
            os.fsync(handle.fileno())

    def _write_batches(self):
        failure = None
        while (item := self._writes.get()) is not None:
            batch = [item]
            deadline = time.monotonic() + .005
            while len(batch) < 100:
                try:
                    batch.append(self._writes.get(timeout=max(0, deadline - time.monotonic())))
                except Empty:
                    break
            closing = batch[-1] is None
            if closing:
                batch.pop()
            if failure is None:
                try:
                    self._flush(self._handle, "".join(lines for lines, _ in batch))
                except OSError as exc:
                    failure = exc
                    self.stop_event.set()
            for _, pending in batch:
                if failure:
                    pending.set_exception(failure)
                else:
                    pending.set_result(None)
            if closing:
                return

    @synchronized
    def reserve(self, context, spec, signal_type, retry, *, input_floor=0, prepare=False):
        if prepare and self.path:
            from .recovery import check_disk
            check_disk(self.path.parent)
        limits = self.settings
        model = context.get("model_label") or spec.get("model_label") or spec["model_id"]
        model_totals = self.by_model[model]
        model_limits = spec.get("token_budget", {})
        strict = limits.get("strict") or model_limits.get("strict")
        cache_key = context.get("cache_key")
        if cache_key in self.unknown_by_key and self.unknown_policy != "retry_with_unknown_usage_record":
            raise UnknownRequest(self.unknown_by_key[cache_key], self.unknown_policy)
        if strict and "max_tokens" not in spec:
            raise BudgetExhausted("Strict budget requires an output cap", "model")
        split = spec.get("generation_mode") == "split_calls"
        divisor = 3 if split else 1
        estimates = {**limits, **model_limits}
        inputs = max(input_floor, math.ceil(estimates.get("estimated_input_tokens_per_round", 2200 if split else 800) / divisor))
        outputs = spec.get("max_tokens", math.ceil(estimates.get("estimated_output_tokens_per_round", 300 if split else 200) / divisor))
        reserved = {"input_tokens": inputs, "output_tokens": outputs, "total_tokens": inputs + outputs}
        while True:
            self.check_dispatch(model)
            if strict and model_totals["unknown_usage"] and not self.isolate_unknown:
                raise BudgetExhausted("Strict budget requires known usage for prior model requests", "model")
            wait = False
            for limit, totals, scope in (("max_global_requests", self.totals, "global"),
                                           ("max_requests_per_model", model_totals, "model")):
                caps = [settings[limit] for settings in (limits, model_limits) if limit in settings]
                if caps:
                    if totals["requests"] >= min(caps):
                        raise BudgetExhausted(limit, scope)
                    wait |= totals["requests"] + totals["reserved"] >= min(caps)
            for limit, field, totals, scope in (("max_global_tokens", "total_tokens", self.totals, "global"),
                    ("max_input_tokens_per_model", "input_tokens", model_totals, "model"),
                    ("max_output_tokens_per_model", "output_tokens", model_totals, "model"),
                    ("max_total_tokens_per_model", "total_tokens", model_totals, "model")):
                caps = [settings[limit] for settings in (limits, model_limits) if limit in settings]
                if caps:
                    required = reserved[field] + totals[field] + totals["estimated_unknown_" + field]
                    if totals["unknown_" + field] or required > min(caps):
                        raise BudgetExhausted(limit, scope)
                    wait |= required + totals["reserved_" + field] > min(caps)
            if not wait:
                break
            self._changed.wait(timeout=.1)
        attempt = self._next_attempt
        status = "reserved" if prepare else "pending"
        event = {**context, "schema_version": 2, "run_id": self.run_id, "request_id": f"{self.run_id}-{attempt}",
                 "attempt": attempt, "attempt_id": retry + 1, "request_timestamp": utc_timestamp(),
                 "experiment_id": context.get("experiment_id", context.get("experiment")),
                 "model_label": model, "model_id": spec["model_id"], "model_family": spec.get("model_family"),
                 "model_version": spec.get("model_version"), "provider_type": spec.get("provider_type"),
                 "deployment_mode": spec.get("deployment_mode", "cloud"),
                 "pricing": {key: estimates[key] for key in RATES | {"currency"}
                             if key != "requests_per_minute" and key in estimates},
                 "generation_mode": spec.get("generation_mode", "unified_call"), "request_status": status,
                 "signal_type": signal_type, "retry_count": int(retry > 0), "request_count": 1,
                 "status": status, "reservation": reserved, **normalize_usage(None)}
        if self.parallel and prepare:
            self._remember(event)
        else:
            self.record(event)
        return event, time.monotonic()

    def check_dispatch(self, model):
        if self.stop_event.is_set():
            raise RunStopped("Run stopped")
        if model in self.paused_models:
            raise ModelPaused(f"Unknown-request circuit open for {model}")

    def dispatch(self, reservation):
        event, _ = reservation
        with self._lock:
            try:
                self.check_dispatch(event["model_label"])
            except (RunStopped, ModelPaused):
                if self.parallel:
                    self._update(event, -1)
                    self.attempts.pop(event["attempt"])
                    self._changed.notify_all()
                raise
            event = {**event, "status": "pending", "request_status": "pending", "dispatch_timestamp": utc_timestamp()}
            pending = self._persist([event]) if self.parallel else None
            if self.parallel:
                self._remember(event)
            else:
                self.record(event)
        if pending:
            pending.result()
        return event, time.monotonic()

    def complete(self, reservation, usage, error=None, accepted_signal=None, details=None, unknown=False):
        event, started = reservation
        status = "request_outcome_unknown" if unknown else "failed" if error else "success"
        latency = time.monotonic() - started
        codes = (details or {}).get("validation_errors") or []
        error_type = (codes[0] if codes else getattr(error, "code", type(error).__name__)) if error else None
        result = {**event, **usage, "status": status, "request_status": status, "response_timestamp": utc_timestamp(),
                  "request_latency_ms": latency * 1000,
                  "error_type": error_type,
                  "http_status": getattr(error, "status_code", None),
                  "request_latency": latency, "failed_request_count": int(error is not None)}
        if accepted_signal is not None:
            result["accepted_signal"] = accepted_signal
        if details:
            result.update({key: details[key] for key in ("validation_status", "validation_errors", "repair_reason",
                           "repair_magnitude") if key in details})
            if details.get("repair_reason"):
                result["original_signal"] = details["parsed_json"]
        if self.archive and details:
            relative = self.archive.write_request(result, details)
            if relative:
                result["archive_path"] = relative
        self.record(result)
        return result

    def write_reports(self, output, plan, **checkpoint):
        from .experiment_runner import atomic_json
        from .usage_reports import write_usage_reports
        output = Path(output)
        model = checkpoint.pop("model_label", None)
        seed = checkpoint.pop("random_seed", None)
        def keep(row):
            return (model is None or row.get("model_label") == model) and (seed is None or row.get("random_seed") == seed)
        with self._lock:
            rows = [row for row in self.attempts.values() if keep(row) and row["status"] != "reserved"]
            reuse = [row for row in self.reuse.values() if keep(row)]
        total = write_usage_reports(output, rows, reuse)
        atomic_json(output / "budget_plan.json", plan)
        atomic_json(output / "budget_actual.json", {**total, **checkpoint,
                    "unknown_usage_affects_remaining_budget": any(not row["usage_available"] for row in rows),
                    "external_requests_attempted": bool(rows), "limits": self.settings})
