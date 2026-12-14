"""Validation for trajectory and manifest artifacts written by the research runner."""
from __future__ import annotations

import math


REQUIRED_JOB_FIELDS = {
    "subject_id", "scenario_id", "sampling_batch", "replicate_id",
    "condition", "parameters", "signal_trace_id",
}
REQUIRED_RESULT_FIELDS = {
    "subject_id", "final_choice", "decision_round", "decision_reason",
    "stop_reason", "threshold_reached", "observed_rounds", "censored", "max_preference",
}
VALID_STOP_REASONS = {
    "threshold_reached", "max_rounds_reached", "provider_failure",
    "invalid_state", "invalid_configuration", "user_cancelled", "budget_exhausted", "request_outcome_unknown",
}


def validate_artifact(artifact):
    if not isinstance(artifact, dict) or artifact.get("status") not in {
        "success", "failure", "cancelled", "calibration_unmatched", "budget_exhausted", "request_outcome_unknown"
    }:
        raise ValueError("Artifact status is invalid")
    missing = REQUIRED_JOB_FIELDS - set(artifact.get("job", {}))
    if missing:
        raise ValueError(f"Artifact job is missing fields: {sorted(missing)}")
    status = artifact["status"]
    if status == "success":
        result = artifact.get("result", {})
        missing = REQUIRED_RESULT_FIELDS - set(result)
        if missing:
            raise ValueError(f"Artifact result is missing fields: {sorted(missing)}")
        if result["stop_reason"] not in VALID_STOP_REASONS:
            raise ValueError(f"Unknown stop reason: {result['stop_reason']}")
        if type(result["threshold_reached"]) is not bool or type(result["censored"]) is not bool:
            raise ValueError("Boolean result fields have invalid types")
        if type(result["observed_rounds"]) is not int or result["observed_rounds"] < 0:
            raise ValueError("observed_rounds must be a nonnegative integer")
        if not math.isfinite(float(result["max_preference"])):
            raise ValueError("max_preference must be finite")
        trajectory = artifact.get("trajectory", [])
        signals = artifact.get("signals", [])
        if len(trajectory) != len(signals):
            raise ValueError("Trajectory and signal counts differ")
        for step in trajectory:
            for field in ("round_t", "W0_h", "M0_h", "P0_h", "U0_h",
                          "W_t_h", "M_t_h", "U_t_h", "S_t_h", "V_t_h", "P_t_h"):
                if field not in step:
                    raise ValueError(f"Trajectory step is missing {field}")
        for signal in signals:
            if not {"A_t_ai", "M_t_ai", "Q_t_ai", "provider", "model", "mode"}.issubset(signal):
                raise ValueError("Signal record is missing required source or signal fields")
    elif status in {"failure", "cancelled", "budget_exhausted", "request_outcome_unknown"}:
        if artifact.get("stop_reason") not in VALID_STOP_REASONS:
            raise ValueError("Failure artifact has invalid stop reason")
    elif not isinstance(artifact.get("calibration"), dict):
        raise ValueError("Unmatched calibration artifact must include its diagnostics")
    return True


def validate_manifest(manifest):
    required = {"configuration_hash", "configuration", "inputs", "plan", "data_audit",
                "sampling_audit", "python", "numpy", "pandas"}
    missing = required - set(manifest)
    if missing:
        raise ValueError(f"Manifest is missing fields: {sorted(missing)}")
    if not isinstance(manifest["configuration_hash"], str) or len(manifest["configuration_hash"]) != 64:
        raise ValueError("Manifest configuration_hash must be a SHA-256 digest")
    if not isinstance(manifest["inputs"], dict) or not manifest["inputs"]:
        raise ValueError("Manifest input identities are required")
    if not {"experiment", "estimated_trajectories", "max_rounds_per_trajectory",
            "conditions", "provider"}.issubset(manifest["plan"]):
        raise ValueError("Manifest plan is incomplete")
    return True
