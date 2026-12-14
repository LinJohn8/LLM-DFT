"""Local request archives, with small atomic files keyed by request identity."""
from __future__ import annotations

import gzip
import json
import os
from pathlib import Path
import re
import tempfile

from .research_data import canonical

ARCHIVE_MODES = ("full", "signals_only", "minimal")
SECRET = re.compile(r"(?i)(\b(?:bearer|api[_ -]?key|authorization|access[_ -]?token|password)\s*[:=]?\s*)([^\s,;\"']+)|\b(?:sk-|xai-|ghp_)[A-Za-z0-9_-]{12,}")
SENSITIVE_FIELDS = {"api_key", "authorization", "x-api-key", "access_token", "password", "headers"}
ARCHIVE_DETAILS = {"actual_prompt", "raw_response_text", "parsed_json", "validated_signal", "finish_reason",
                   "response_metadata", "error_class", "error_message"}


def redact(value, secret=None):
    if isinstance(value, str):
        if secret:
            value = value.replace(secret, "[REDACTED]")
        bearer = re.sub(r"(?i)bearer +[^ ,;]+", "Bearer [REDACTED]", value)
        return SECRET.sub(lambda m: (m.group(1) or "") + "[REDACTED]", bearer)
    if isinstance(value, dict):
        return {key: redact(item, secret) for key, item in value.items() if key.lower() not in SENSITIVE_FIELDS}
    if isinstance(value, list):
        return [redact(item, secret) for item in value]
    return value


def archive_plan(config, maximum_iterations, maximum_requests):
    mode = config.get("archiving", "full")
    if mode not in ARCHIVE_MODES:
        raise ValueError("archiving must be full, signals_only or minimal")
    round_bytes = {"full": 8000, "signals_only": 1200, "minimal": 0}[mode]
    request_bytes = {"full": 5500, "signals_only": 2000, "minimal": 1200}[mode]
    return {"mode": mode, "request_compression": "gzip" if mode != "minimal" else None,
            "replay_export_supported": mode != "minimal" and config.get("logging", {}).get("save_trajectory", True),
            "estimated_storage_bytes": maximum_iterations * round_bytes + maximum_requests * request_bytes,
            "storage_basis": {"bytes_per_round": round_bytes, "bytes_per_attempt": request_bytes,
                              "note": "Planning approximation before filesystem overhead."}}


def sync_directory(path):
    if os.name != "nt":
        descriptor = os.open(path, os.O_RDONLY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)


def write_gzip_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
        try:
            with gzip.GzipFile(fileobj=handle, mode="wb", mtime=0, compresslevel=3) as compressed:
                compressed.write(canonical(payload).encode("utf-8"))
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


class RequestArchive:
    def __init__(self, output, mode):
        self.output, self.mode = Path(output), mode

    @staticmethod
    def relative_path(event):
        return Path("artifacts", "llm_requests", f"{event['attempt'] // 1000:06d}", event["request_id"] + ".json.gz")

    def recover(self, pending):
        if not pending.get("request_id"):
            return None
        relative = self.relative_path(pending)
        path = self.output / relative
        if not path.is_file():
            return None
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            event = json.load(handle)
        if event.get("request_id") != pending["request_id"] or event.get("status") not in {"success", "failed", "request_outcome_unknown"}:
            raise ValueError("Archived request does not match its pending journal event")
        return {**{key: value for key, value in event.items() if key not in ARCHIVE_DETAILS},
                "archive_path": relative.as_posix()}

    def write_request(self, event, details):
        if self.mode == "minimal":
            return None
        path = self.relative_path(event)
        if self.mode == "signals_only":
            details = {key: item for key, item in details.items() if key not in {"actual_prompt", "raw_response_text"}}
        write_gzip_json(self.output / path, {**event, **details})
        return path.as_posix()


def inspect_archive(output, *, request_id=None, model=None, subject=None, round_t=None):
    root = Path(output)
    if not root.is_dir():
        raise FileNotFoundError(root)
    paths = root.glob("**/artifacts/llm_requests/*/*.json.gz")
    count, size, records = 0, 0, []
    filters = {"request_id": request_id, "model_label": model, "subject_id": subject, "round_t": round_t}
    for path in paths:
        count += 1
        size += path.stat().st_size
        if not any(value is not None for value in filters.values()) or request_id and path.name != request_id + ".json.gz":
            continue
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            row = json.load(handle)
        if all(value is None or row.get(key) == value for key, value in filters.items()):
            records.append({"path": str(path), **row})
    return {"archive_files": count, "archive_bytes": size, "matches": records}
