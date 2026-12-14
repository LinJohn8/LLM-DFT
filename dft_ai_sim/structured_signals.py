"""Transport negotiation and validation for the shared numeric signal protocol."""
from __future__ import annotations

import json
import math

MODES = {"auto", "json_schema", "json_object", "prompt_json", "local_grammar"}
FIELDS = {"attention": ("A_t_ai",), "evaluation": ("M_t_ai",), "confidence": ("Q_t_ai",),
          "unified": ("A_t_ai", "M_t_ai", "Q_t_ai")}
ANTHROPIC_TYPES = {"anthropic_compatible", "minimax_anthropic"}


class SignalOutputError(ValueError):
    def __init__(self, code):
        self.code = code
        super().__init__(code)


def signal_schema(n, k, signal_type="unified", *, constraints=True):
    number = {"type": "number", **({"minimum": 0, "maximum": 1} if constraints else {})}
    def array(items, size):
        return {"type": "array", "items": items, **({"minItems": size, "maxItems": size} if constraints else {})}
    fields = {"A_t_ai": array(number, k), "M_t_ai": array(array(number, k), n), "Q_t_ai": number}
    return {"type": "object", "additionalProperties": False, "required": list(FIELDS[signal_type]),
            "properties": {key: fields[key] for key in FIELDS[signal_type]}}


def output_mode(spec):
    cap = spec.get("capabilities", {})
    kind = spec.get("provider_type")
    anthropic = kind in ANTHROPIC_TYPES
    schema = cap.get("supports_json_schema", False) and kind != "deepseek"
    json_object = not anthropic and cap.get("supports_json_object", cap.get("response_format", True))
    grammar = not anthropic and spec.get("deployment_mode") == "local" and cap.get("supports_local_grammar", False)
    requested = spec.get("structured_output_mode", "auto")
    if requested == "auto":
        if schema and (anthropic or cap.get("supports_strict_schema")):
            return "json_schema"
        return "json_object" if json_object else "json_schema" if schema else "prompt_json"
    supported = {"json_schema": schema, "json_object": json_object, "local_grammar": grammar, "prompt_json": True}
    if not supported.get(requested):
        raise ValueError(f"Structured output mode {requested} is unsupported by this adapter or capability configuration")
    return requested


def output_parameters(spec, n, k, signal_type):
    mode = output_mode(spec)
    if mode == "prompt_json":
        return mode, {}
    if mode == "json_object":
        return mode, {"response_format": {"type": "json_object"}}
    capabilities = spec.get("capabilities", {})
    schema = signal_schema(n, k, signal_type, constraints=capabilities.get("supports_schema_constraints", False))
    if spec.get("provider_type") in ANTHROPIC_TYPES:
        return mode, {"extra_body": {"output_config": {"format": {"type": "json_schema", "schema": schema}}}}
    if mode == "local_grammar":
        return mode, {"response_format": {"type": "json_object", "schema": schema}}
    return mode, {"response_format": {"type": "json_schema", "json_schema": {
        "name": "dft_signal_" + signal_type, "schema": schema,
        "strict": capabilities.get("supports_strict_schema", False)}}}


def decode_signal(raw):
    def unique(pairs):
        result = dict(pairs)
        if len(result) != len(pairs):
            raise SignalOutputError("schema_violation")
        return result

    def nonfinite(_):
        raise SignalOutputError("nonfinite_value")

    try:
        return json.loads(raw or "", object_pairs_hook=unique, parse_constant=nonfinite)
    except (json.JSONDecodeError, TypeError) as exc:
        raise SignalOutputError("invalid_json") from exc


def check_signal(payload, n, k, signal_type, *, repair=False):
    fields = set(FIELDS[signal_type])
    if not isinstance(payload, dict):
        raise SignalOutputError("schema_violation")
    if fields - payload.keys():
        raise SignalOutputError("missing_field")
    if payload.keys() - fields:
        raise SignalOutputError("schema_violation")
    changes = []

    def scalar(value):
        if type(value) not in (int, float):
            raise SignalOutputError("schema_violation")
        if type(value) is float and not math.isfinite(value):
            raise SignalOutputError("nonfinite_value")
        if 0 <= value <= 1:
            return value
        if not repair:
            raise SignalOutputError("out_of_range")
        repaired = min(1, max(0, value))
        changes.append(("out_of_range", abs(repaired - value)))
        return repaired

    def vector(values, size, transform):
        if not isinstance(values, list) or len(values) != size:
            raise SignalOutputError("invalid_shape")
        return [transform(value) for value in values]

    accepted = {}
    if "A_t_ai" in payload:
        attention = vector(payload["A_t_ai"], k, scalar)
        total = math.fsum(attention)
        if not math.isclose(total, 1, abs_tol=1e-8, rel_tol=0):
            if not repair or total == 0:
                raise SignalOutputError("attention_not_normalized")
            normalized = [item / total for item in attention]
            changes.append(("attention_not_normalized", sum(abs(a - b) for a, b in zip(attention, normalized))))
            attention = normalized
        accepted["A_t_ai"] = attention
    if "M_t_ai" in payload:
        accepted["M_t_ai"] = vector(payload["M_t_ai"], n, lambda row: vector(row, k, scalar))
    if "Q_t_ai" in payload:
        accepted["Q_t_ai"] = scalar(payload["Q_t_ai"])
    return accepted, {"repair_reason": sorted({name for name, _ in changes}),
                      "repair_magnitude": sum(value for _, value in changes)}
