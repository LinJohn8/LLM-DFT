"""Durable round batches and read-only experiment recovery reports."""
from __future__ import annotations

from collections import Counter
import gzip
import json
import math
from pathlib import Path
import shutil

import numpy as np

from .research_data import digest
from .runtime_archive import write_gzip_json

POLICIES = {"stop_and_review", "retry_with_unknown_usage_record", "skip_affected_trajectory"}
ROUND_BYTES = 4096
DISK_RESERVE_BYTES = 1024 * 1024


def check_disk(path, planned_bytes=0):
    if shutil.disk_usage(path).free < planned_bytes + DISK_RESERVE_BYTES:
        raise OSError("Insufficient free space for planned archives and recovery state")


def recovery_settings(config):
    explicit = "execution_mode" in config
    settings = {"checkpoint_interval_rounds": 1,
                "unknown_request_policy": "skip_affected_trajectory" if explicit else "stop_and_review",
                "retry_failed": True, "max_consecutive_unknown_per_model": 5, **config.get("recovery", {})}
    if set(settings) != {"checkpoint_interval_rounds", "unknown_request_policy", "retry_failed",
                         "max_consecutive_unknown_per_model"} or (
            type(settings["checkpoint_interval_rounds"]) is not int or settings["checkpoint_interval_rounds"] < 1
            or type(settings["max_consecutive_unknown_per_model"]) is not int
            or settings["max_consecutive_unknown_per_model"] < 1
            or settings["unknown_request_policy"] not in POLICIES or type(settings["retry_failed"]) is not bool):
        raise ValueError("Invalid recovery settings")
    return settings


class RoundJournal:
    def __init__(self, path, identity=None, interval=1):
        self.path = Path(path)
        self.identity = identity
        self.interval = interval
        self.last = 0
        self.head = None
        self.buffer = []
        self.state = None
        self.damaged_tail = None

    def load(self):
        steps, signals = [], []
        files = sorted(self.path.glob("*.json.gz"))
        for index, path in enumerate(files):
            try:
                with gzip.open(path, "rt", encoding="utf-8") as handle:
                    record = json.load(handle)
                checksum = record.pop("sha256")
                if checksum != digest(record) or record["schema_version"] != 1 or record["previous"] != self.head:
                    raise ValueError("Invalid round commit checksum, version or chain")
                records = record["rounds"]
                positions = list(range(self.last + 1, self.last + 1 + len(records)))
                if not records or path.name != f"{positions[0]:08d}.json.gz" or any(
                        row["step"]["round_t"] != number or row["signal"]["round_t"] != number
                        for row, number in zip(records, positions)):
                    raise ValueError("Noncontiguous round commit")
                state = record["engine"]
                valid_state_keys = {
                    "done", "final_round", "final_reason", "final_preference",
                    "cumulative_strength", "rng_state",
                }
                if "fixed_ai_evaluation" in state:
                    valid_state_keys.add("fixed_ai_evaluation")
                if (record["last_completed_round"] != positions[-1] or record["next_round"] != positions[-1] + 1
                        or type(state["done"]) is not bool or type(state["final_round"]) is not int
                        or set(state) != valid_state_keys
                        or len(state["cumulative_strength"]) != 2
                        or not all(math.isfinite(value) for value in state["cumulative_strength"])
                        or ("fixed_ai_evaluation" in state and state["fixed_ai_evaluation"] is not None
                            and not np.isfinite(np.asarray(state["fixed_ai_evaluation"], dtype=float)).all())
                        or self.state and self.state["done"]):
                    raise ValueError("Invalid resume state")
            except (ValueError, KeyError, TypeError, EOFError, gzip.BadGzipFile, OSError) as exc:
                if index != len(files) - 1:
                    raise ValueError(f"Invalid interior round commit: {path}") from exc
                self.damaged_tail = path.name
                break
            if self.identity is None:
                self.identity = record["identity"]
            elif self.identity != record["identity"]:
                raise ValueError(f"Checkpoint identity mismatch: {path}")
            self.last, self.head, self.state = positions[-1], checksum, state
            steps.extend(row["step"] for row in records)
            signals.extend(row["signal"] for row in records)
        return (steps, signals, self.state) if steps else None

    def stage(self, step, signal, engine):
        self.state = engine
        self.buffer.append({"step": step, "signal": signal})
        if len(self.buffer) >= self.interval or engine["done"]:
            self.flush()

    def flush(self):
        if not self.buffer:
            return
        last = self.buffer[-1]["step"]["round_t"]
        record = {"schema_version": 1, "identity": self.identity, "previous": self.head,
                  "last_completed_round": last, "next_round": last + 1,
                  "rounds": self.buffer, "engine": self.state}
        checksum = digest(record)
        write_gzip_json(self.path / f"{self.last + 1:08d}.json.gz", {**record, "sha256": checksum})
        self.head, self.last = checksum, last
        self.buffer.clear()


def recover_status(output):
    from .usage_reports import read_request_events, totals
    root = Path(output)
    if not root.is_dir():
        raise FileNotFoundError(root)
    def read(path):
        return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    run = read(root / "run_configuration.json")
    progress = read(root / "progress.json")
    if not progress:
        children = [read(path) for path in root.glob("**/progress.json")]
        progress = max(children, key=lambda entry: entry.get("timestamp", ""), default={})
    jobs = {}
    for path in root.glob("**/trajectories/*.json"):
        jobs[(path.parent.parent, path.stem)] = read(path)["status"]
    journals = []
    for folder in root.glob("**/round_checkpoints/*"):
        key = (folder.parent.parent, folder.name)
        if not folder.is_dir() or jobs.get(key) == "success":
            continue
        journal = RoundJournal(folder)
        journal.load()
        jobs.setdefault(key, "interrupted")
        journals.append({"identity": journal.identity, "last_completed_round": journal.last,
                         "next_round": None if (journal.state or {}).get("done") else journal.last + 1,
                         "damaged_tail": journal.damaged_tail, "method": "resume_round" if journal.last else "recompute"})
    requests, reuse = read_request_events(root)
    usage = totals(list(requests.values()), list(reuse.values()))
    budget = run.get("configuration", {}).get("budget", {})
    total_jobs = run.get("trajectories")
    try:
        from .token_budget import request_lock
        if (root / ".request.lock").exists():
            with request_lock(root / ".request.lock"):
                running = False
        else:
            running = False
    except ValueError:
        running = True
    active = (progress.get("job_id"), progress.get("status"))
    if active[0] and active[1] == "running":
        job_key = next((key for key in jobs if key[1] == active[0]), (root, active[0]))
        if jobs.get(job_key) != "success":
            jobs[job_key] = "running" if running else "interrupted"
    counts = Counter(jobs.values())
    return {"run_id": progress.get("run_id") or read(root / "run_id.json").get("run_id"),
            "running": running, "interrupted": bool(not running and progress.get("status") == "running"),
            "total_jobs": total_jobs, "completed": counts["success"], "task_statuses": dict(counts),
            "not_started": max(0, total_jobs - len(jobs)) if total_jobs is not None else None,
            "progress": progress, "recoverable_jobs": journals, "usage": usage,
            "reusable_requests": sum("accepted_signal" in event for event in requests.values()),
            "remaining_global_requests": max(0, budget["max_global_requests"] - len(requests)) if "max_global_requests" in budget else None,
            "remaining_global_tokens": max(0, budget["max_global_tokens"] - (usage["total_tokens"] or 0))
                if "max_global_tokens" in budget and not usage["unknown_usage_requests"] else None,
            "disk_free_bytes": shutil.disk_usage(root).free}
