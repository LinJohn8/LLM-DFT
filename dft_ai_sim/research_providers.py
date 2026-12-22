"""Strict signal validation and replay for research workflows."""
from __future__ import annotations

from dataclasses import dataclass, field
import json
import os
from email.utils import parsedate_to_datetime
import random
import time
from typing import Mapping
from urllib.parse import urlsplit

import numpy as np

from .research_data import digest
from .rate_limit import wait_for_rate_limit
from .token_budget import BudgetExhausted, ModelPaused, RequestLedger, RunStopped, UnknownRequest, normalize_usage
from .runtime_archive import redact
from .structured_signals import SignalOutputError, check_signal, decode_signal, output_parameters

LIVE_TYPES = {"openai_compatible", "deepseek", "minimax_openai", "minimax_anthropic", "anthropic_compatible"}
SIGNAL_KEYS = ("A_t_ai", "M_t_ai", "Q_t_ai")


def retry_delay(error, attempt):
    headers = getattr(getattr(error, "response", None), "headers", {})
    value = headers.get("Retry-After")
    try:
        delay = float(value)
    except (ValueError, TypeError):
        try:
            delay = parsedate_to_datetime(value).timestamp() - time.time()
        except (ValueError, TypeError, OverflowError):
            delay = 0
    if not np.isfinite(delay):
        delay = 0
    return max(delay, min(30, .5 * 2 ** min(attempt, 6))) + random.uniform(0, .25)


def check_context(spec, state_source):
    mode = spec.get("context_mode", "task_only")
    if spec.get("state_source", state_source) != state_source:
        raise ValueError("Provider state_source must match the experiment data source")
    endpoint = urlsplit(spec["base_url"])
    port = endpoint.port
    if port == 0:
        raise ValueError("Invalid provider endpoint port")
    if endpoint.username or endpoint.password or endpoint.query or endpoint.fragment or not endpoint.hostname:
        raise ValueError("Invalid provider endpoint")
    local = spec.get("deployment_mode") == "local" or mode == "local_closed_loop"
    if local:
        if endpoint.scheme not in {"http", "https"} or endpoint.hostname not in {"127.0.0.1", "::1"}:
            raise ValueError("Local inference requires a literal loopback endpoint")
    if mode == "local_closed_loop":
        if endpoint.scheme not in {"http", "https"} or endpoint.hostname not in {"127.0.0.1", "::1"} or not spec.get("allow_local_state"):
            raise ValueError("Local state requires explicit permission and a literal loopback endpoint")
    elif not local and endpoint.scheme != "https":
        raise ValueError("External research endpoints require HTTPS")
    if mode in {"synthetic_state", "synthetic_closed_loop"} and state_source != "synthetic":
        raise ValueError("External state feedback requires synthetic data")
    return mode


def provider_credentials(spec, state_source):
    for name in ("model_id", "base_url"):
        if not isinstance(spec.get(name), str) or not spec[name].strip():
            raise ValueError(f"Missing provider field: {name}")
    mode = check_context(spec, state_source)
    if spec["model_id"].startswith("configure-model") or urlsplit(spec["base_url"]).hostname == "api.example.invalid":
        raise ValueError("Replace placeholder model IDs and endpoints before execution")
    local = spec.get("deployment_mode") == "local" or mode == "local_closed_loop"
    variable = spec.get("api_key_env")
    key = "local-inference" if local and not variable else os.environ.get(variable or "", "")
    if not key.strip():
        raise ValueError(f"Missing provider environment variable: {variable}")
    return mode, local, key


def preflight_models(config):
    specs = config["provider"].get("models", {"single": config["provider"]})
    source = "synthetic" if config["data"].get("synthetic") else "questionnaire"
    for spec in specs.values():
        if spec.get("enabled", True) and spec["provider_type"] in LIVE_TYPES:
            provider_credentials(spec, source)


@dataclass(frozen=True)
class AISignal:
    attention: np.ndarray
    evaluation: np.ndarray
    confidence: float
    metadata: Mapping[str, object] = field(default_factory=dict)

    def validate(self, n_options, n_attributes):
        attention = np.asarray(self.attention, dtype=float)
        evaluation = np.asarray(self.evaluation, dtype=float)
        confidence = float(self.confidence)
        if attention.shape != (n_attributes,) or evaluation.shape != (n_options, n_attributes):
            raise ValueError("AI signal dimensions do not match the task")
        if not np.isfinite(attention).all() or not np.isfinite(evaluation).all() or not np.isfinite(confidence):
            raise ValueError("AI signal contains nonfinite values")
        if ((attention < 0) | (attention > 1)).any() or not np.isclose(attention.sum(), 1.0, atol=1e-8, rtol=0):
            raise ValueError("Attention must be nonnegative and sum to one")
        if ((evaluation < 0) | (evaluation > 1)).any() or not 0 <= confidence <= 1:
            raise ValueError("Evaluation and confidence must lie in [0, 1]")
        return self

    def as_payload(self):
        return {"A_t_ai": np.asarray(self.attention, dtype=float),
                "M_t_ai": np.asarray(self.evaluation, dtype=float), "Q_t_ai": self.confidence,
                **self.metadata, "fallback_used": False}


def validate_payload(payload, n_options, n_attributes):
    missing = {"A_t_ai", "M_t_ai", "Q_t_ai"} - payload.keys()
    if missing:
        raise ValueError(f"Missing AI signal fields: {sorted(missing)}")
    return AISignal(payload["A_t_ai"], payload["M_t_ai"], payload["Q_t_ai"],
                    {k: v for k, v in payload.items() if k not in {"A_t_ai", "M_t_ai", "Q_t_ai"}}).validate(
                        n_options, n_attributes)


class CheckedProvider:
    def __init__(self, provider, n_options, n_attributes, *, task_only_context=False):
        self.provider, self.n_options, self.n_attributes = provider, n_options, n_attributes
        self.task_only_context = task_only_context

    def generate_ai_signals(self, subject_state, round_t):
        try:
            if self.task_only_context:
                subject_state = {
                    "attribute_profile": np.full(self.n_attributes, 1 / self.n_attributes),
                    "W0_h": np.full(self.n_attributes, 1 / self.n_attributes),
                    "W_t_h": np.full(self.n_attributes, 1 / self.n_attributes),
                    "M_t_h": np.full((self.n_options, self.n_attributes), .5),
                    "P_t_h": np.zeros(self.n_options),
                    "U_t_h": np.full((self.n_options, self.n_attributes), .5),
                    "ai_history": [],
                }
            payload = self.provider.generate_ai_signals(subject_state, round_t)
            if payload.get("fallback_used", False):
                raise RuntimeError("Research provider used fallback")
            validated = validate_payload(payload, self.n_options, self.n_attributes).as_payload()
            audit = dict(validated.get("_audit", {}))
            clean = {key: validated[key] for key in SIGNAL_KEYS}
            audit.setdefault("original_signal", clean)
            audit.setdefault("validated_signal", clean)
            validated["_audit"] = audit
            return validated
        except (BudgetExhausted, ModelPaused, RunStopped, UnknownRequest, OSError):
            raise
        except Exception as exc:
            code = getattr(exc, "code", None)
            error_type = type(exc.__cause__).__name__ if code == "invalid_json" else type(exc).__name__
            raise SignalProviderError(error_type, getattr(exc, "status_code", None), code=code) from exc


class SignalProviderError(RuntimeError):
    """A provider request or its signal validation failed."""

    def __init__(self, error_type, status_code=None, *, code=None):
        super().__init__(error_type)
        self.provider_error_type = error_type
        self.status_code = status_code
        self.code = code


class SignalNoiseProvider:
    def __init__(self, provider, config):
        self.provider, self.config = provider, config

    def generate_ai_signals(self, subject_state, round_t):
        payload = dict(self.provider.generate_ai_signals(subject_state, round_t))
        if not self.config.signal_noise_enabled:
            return payload
        from .research_data import random_stream
        rng = random_stream(self.config.random_seed, "artificial_ai_noise",
                            self.config.sampling_batch_id, self.config.replicate_id,
                            subject_state.get("subject_id", ""), self.config.scenario_name, round_t)
        original_attention = np.asarray(payload["A_t_ai"], dtype=float)
        original_evaluation = np.asarray(payload["M_t_ai"], dtype=float)
        original_confidence = float(payload["Q_t_ai"])
        noisy_attention_raw = original_attention + rng.normal(
            0, self.config.signal_noise_scale, size=original_attention.shape)
        noisy_attention = np.clip(noisy_attention_raw, 0, None)
        total = float(noisy_attention.sum())
        if total <= 1e-14:
            raise ValueError("Artificial attention noise produced a zero-sum signal")
        noisy_evaluation_raw = original_evaluation + rng.normal(
            0, self.config.signal_noise_scale, size=original_evaluation.shape)
        noisy_confidence_raw = original_confidence + rng.normal(0, self.config.signal_noise_scale)
        payload["A_t_ai"] = noisy_attention / total
        payload["M_t_ai"] = np.clip(noisy_evaluation_raw, 0, 1)
        payload["Q_t_ai"] = float(np.clip(noisy_confidence_raw, 0, 1))
        audit = dict(payload.get("_audit", {}))
        audit["signal_noise"] = {
            "distribution": self.config.signal_noise_distribution,
            "scale": self.config.signal_noise_scale,
            "attention_l2": float(np.linalg.norm(payload["A_t_ai"] - original_attention)),
            "evaluation_l2": float(np.linalg.norm(payload["M_t_ai"] - original_evaluation)),
            "confidence_delta": payload["Q_t_ai"] - original_confidence,
            "attention_clipped": int(np.sum(noisy_attention_raw < 0)),
            "evaluation_clipped": int(np.sum((noisy_evaluation_raw < 0) | (noisy_evaluation_raw > 1))),
            "confidence_clipped": int(noisy_confidence_raw < 0 or noisy_confidence_raw > 1),
        }
        payload["_audit"] = audit
        return validate_payload(payload, original_evaluation.shape[0], original_attention.shape[0]).as_payload()


class SignalScaleProvider:
    def __init__(self, provider, scale):
        self.provider, self.scale = provider, float(scale)

    def generate_ai_signals(self, subject_state, round_t):
        payload = dict(self.provider.generate_ai_signals(subject_state, round_t))
        attention = np.asarray(payload["A_t_ai"], dtype=float)
        evaluation = np.asarray(payload["M_t_ai"], dtype=float)
        uniform = np.full_like(attention, 1.0 / len(attention))
        payload["A_t_ai"] = uniform + self.scale * (attention - uniform)
        payload["M_t_ai"] = .5 + self.scale * (evaluation - .5)
        payload["Q_t_ai"] = .5 + self.scale * (float(payload["Q_t_ai"]) - .5)
        audit = dict(payload.get("_audit", {}))
        audit["signal_scale"] = {"scale": self.scale}
        payload["_audit"] = audit
        return validate_payload(payload, len(evaluation), len(attention)).as_payload()


class MockProvider:
    def __init__(self, signal):
        self.signal = signal

    def generate_ai_signals(self, subject_state, round_t):
        return self.signal.as_payload()


class UnusedSignals:
    """Numerical placeholders are internal to DFT's disabled pathways."""
    def __init__(self, scenario):
        self.shape = (len(scenario["options"]), len(scenario["attribute_names"]))

    def generate_ai_signals(self, subject_state, round_t):
        return {"A_t_ai": np.full(self.shape[1], 1 / self.shape[1]), "M_t_ai": np.full(self.shape, .5),
                "Q_t_ai": .5, "provider": "none", "mode": "not_requested",
                "_audit": {"ai_reference_available": False}}


class ConfidenceOverride:
    def __init__(self, provider, confidence):
        self.provider, self.confidence = provider, confidence

    def generate_ai_signals(self, subject_state, round_t):
        payload = dict(self.provider.generate_ai_signals(subject_state, round_t))
        audit = dict(payload.get("_audit", {}))
        base = {key: payload[key] for key in SIGNAL_KEYS}
        audit.setdefault("original_signal", base)
        audit.setdefault("validated_signal", base)
        audit["confidence_override"] = {"original": payload["Q_t_ai"], "used": self.confidence}
        payload["_audit"] = audit
        payload["Q_t_ai"] = self.confidence
        return payload


class ReplayProvider:
    """Use a distinct exact trace key for every subject, scenario and round."""
    def __init__(self, path, scenario_id, signal_source_id, signal_trace_id, records=None):
        self.scenario_id = str(scenario_id)
        self.source_id, self.trace_id = str(signal_source_id), str(signal_trace_id)
        from .signal_bank import read_bank
        self.records = read_bank(path) if records is None else records

    def generate_ai_signals(self, subject_state, round_t):
        key = (str(subject_state["subject_id"]), self.scenario_id, str(round_t), self.source_id, self.trace_id)
        from .signal_bank import replay_record
        record = replay_record(self.records, key)
        if record is None:
            raise KeyError(f"Missing replay signal: {key}")
        if record.get("generation_status", record.get("status", "success")) != "success":
            raise ValueError(f"Replay signal is not successful: {key}")
        return {"A_t_ai": record["A_t_ai"], "M_t_ai": record["M_t_ai"], "Q_t_ai": record["Q_t_ai"],
                "provider": record.get("provider_type", record.get("provider", "unknown")),
                "model": record.get("model_id", record.get("model", "unknown")),
                "mode": "replay", "signal_source_id": self.source_id, "signal_trace_id": self.trace_id,
                "_audit": {"replay_metadata": {key: record.get(key) for key in
                           ("capture_protocol", "source_condition", "context_mode", "prompt_version", "original_decision_round")} | {
                               "source_usage": [{"request_id": item.get("request_id"), "total_tokens": item.get("total_tokens")}
                                                for item in record.get("request_usage", [])]},
                           "signal_hash": digest({k: record[k] for k in ("A_t_ai", "M_t_ai", "Q_t_ai")})}}


class OpenAICompatibleProvider:
    """Explicit model and endpoint, with unified JSON signals and no fallback."""
    def __init__(self, spec, scenario, *, allow_live, ledger=None, state_source="questionnaire"):
        if not allow_live:
            raise PermissionError("Live provider requires explicit --allow-live authorization")
        from openai import OpenAI
        self.context_mode, local, key = provider_credentials(spec, state_source)
        self.spec, self.scenario = dict(spec), scenario
        self.kind = spec.get("provider_type", "openai_compatible")
        self.state_source = state_source
        self.ledger = ledger or RequestLedger()
        self.request_context = {}
        self.secret = key
        self.anthropic = self.kind in {"minimax_anthropic", "anthropic_compatible"}
        kwargs = {"api_key": key, "base_url": spec["base_url"],
                  "timeout": float(spec.get("timeout", 60)), "max_retries": 0}
        if local:
            import httpx
            kwargs["http_client"] = httpx.Client(trust_env=False, follow_redirects=False)
        if self.anthropic:
            from anthropic import Anthropic
            self.client = Anthropic(**kwargs)
        else:
            self.client = OpenAI(**kwargs)

    def generate_ai_signals(self, subject_state, round_t):
        options = [option["name"] for option in self.scenario["options"]]
        attributes = self.scenario["attribute_names"]
        arrays = {key: np.asarray(subject_state[key]) for key in
                  ("attribute_profile", "W_t_h", "M_t_h", "P_t_h", "U_t_h")}
        if self.context_mode == "synthetic_closed_loop":
            arrays = {key: np.round(value, 3) for key, value in arrays.items()}
        state = {key: value.tolist() for key, value in arrays.items()}
        context = json.dumps({"options": self.scenario["options"], "attributes": attributes, "state": state},
                             ensure_ascii=False)
        requests = []
        originals = {}

        def request(instruction, signal_type):
            prompt = instruction + " Use the option and attribute order given. Data: " + context
            capability = self.spec.get("capabilities", {})
            structured_mode, structure = output_parameters(self.spec, len(options), len(attributes), signal_type)
            request_options = {"model": self.spec["model_id"],
                               "messages": [{"role": "user", "content": prompt}], **structure}
            omitted = ["response_format"] if structured_mode == "prompt_json" else []
            configured = {**self.spec.get("reasoning_settings", {}), **self.spec}
            for name in ("temperature", "top_p", "max_tokens", "seed", "reasoning_effort"):
                if configured.get(name) is None:
                    continue
                native = not self.anthropic or name != "seed"
                if self.anthropic and name == "reasoning_effort":
                    if capability.get("supports_reasoning_effort", capability.get("reasoning_effort", False)):
                        request_options.setdefault("extra_body", {}).setdefault("output_config", {})["effort"] = configured[name]
                        continue
                    native = False
                if native and capability.get("supports_" + name, capability.get(name, True)):
                    request_options[name] = configured[name]
                elif self.spec.get("unsupported_parameter_policy", "omit") == "reject":
                    raise ValueError(f"Unsupported request parameter: {name}")
                else:
                    omitted.append(name)
            if self.anthropic:
                request_options.setdefault("max_tokens", 200)
            elif "max_tokens" in request_options and self.spec.get("output_limit_field") == "max_completion_tokens":
                request_options["max_completion_tokens"] = request_options.pop("max_tokens")
            if configured.get("thinking") is not None:
                if self.anthropic and capability.get("supports_thinking", True):
                    request_options["thinking"] = configured["thinking"]
                elif self.kind == "deepseek" and capability.get("supports_thinking", False):
                    request_options.setdefault("extra_body", {})["thinking"] = configured["thinking"]
                elif self.spec.get("unsupported_parameter_policy", "omit") == "reject":
                    raise ValueError("Unsupported request parameter: thinking")
                else:
                    omitted.append("thinking")
            audit = {"prompt_hash": digest(prompt), "request_settings": {k: v for k, v in request_options.items()
                     if k != "messages"}, "omitted_options": omitted, "prompt_version": "research_v2",
                     "structured_output_mode": structured_mode, "state_hash": digest(state)}
            identity = {"model_label": self.spec.get("model_label") or self.spec["model_id"],
                        "model_family": self.spec.get("model_family"), "model_id": self.spec["model_id"],
                        "deployment_mode": "local" if self.context_mode == "local_closed_loop" else self.spec.get("deployment_mode", "cloud"),
                        "generation_mode": self.spec.get("generation_mode", "unified_call"), "signal_type": signal_type,
                        **{key: value for key, value in self.request_context.items() if value is not None},
                        **audit, "round_t": round_t}
            cache_key = digest([self.kind, self.spec["base_url"], self.spec.get("model_version"), signal_type, identity]) if self.ledger.path else None
            if cache_key in self.ledger.cache:
                event = self.ledger.cache[cache_key]
                originals.update(event.get("original_signal", event["accepted_signal"]))
                self.ledger.note_reuse(identity, event, "cached_response_reuse")
                requests.append({**audit, "signal_type": signal_type, "reused_attempt": event["attempt"],
                                 "request_id": event.get("request_id"), "total_tokens": event.get("total_tokens"),
                                 "request_count": 0, "request_latency": 0.0})
                return event["accepted_signal"]
            network_left = self.spec.get("max_retries", 2)
            format_left = self.spec.get("format_retries", 0)
            for attempt in range(network_left + format_left + 1):
                model = identity["model_label"]
                self.ledger.check_dispatch(model)
                rpm = self.spec.get("requests_per_minute", self.ledger.settings.get("requests_per_minute"))
                wait_for_rate_limit((self.ledger.run_id, model), rpm)
                budget_spec = {k: v for k, v in self.spec.items() if k != "max_tokens"}
                cap = request_options.get("max_tokens", request_options.get("max_completion_tokens"))
                if cap is not None:
                    budget_spec["max_tokens"] = cap
                if self.context_mode == "local_closed_loop":
                    budget_spec["deployment_mode"] = "local"
                strict = self.ledger.settings.get("strict") or self.spec.get("token_budget", {}).get("strict")
                input_floor = len(prompt.encode("utf-8")) + len(json.dumps(structure).encode("utf-8")) + 64 if strict else 0
                usage = normalize_usage(None, anthropic=self.anthropic)
                raw, parsed, finish = None, None, None
                details = {"actual_prompt": prompt}
                try:
                    with self.ledger.request_slots:
                        ticket = self.ledger.reserve({**identity, "cache_key": cache_key}, budget_spec,
                                                     signal_type, attempt, input_floor=input_floor, prepare=True)
                        ticket = self.ledger.dispatch(ticket)
                        if self.anthropic:
                            response = self.client.messages.create(**request_options)
                        else:
                            response = self.client.chat.completions.create(**request_options)
                    report = getattr(response, "usage", None)
                    usage = normalize_usage(report.model_dump() if report is not None else None, anthropic=self.anthropic,
                        source="local_server" if budget_spec.get("deployment_mode") == "local" else "provider")
                    details["response_metadata"] = {name: getattr(response, name, None) for name in
                                                    ("id", "model", "created", "system_fingerprint", "_request_id")}
                    timings = getattr(response, "timings", None)
                    if isinstance(timings, dict):
                        details["response_metadata"]["timings"] = timings
                    if self.anthropic:
                        raw = "".join(block.text for block in response.content if block.type == "text")
                        finish = getattr(response, "stop_reason", None)
                        refusal = finish == "refusal"
                    else:
                        choice = response.choices[0]
                        raw = choice.message.content
                        finish = getattr(choice, "finish_reason", None)
                        refusal = getattr(choice.message, "refusal", None) or finish == "content_filter"
                    if refusal:
                        raise SignalOutputError("model_refusal")
                    if finish in {"length", "max_tokens"}:
                        raise SignalOutputError("truncated_output")
                    parsed = decode_signal(raw)
                    accepted, repair = check_signal(parsed, len(options), len(attributes), signal_type,
                                                   repair=self.spec.get("numeric_policy") == "clip_normalize")
                except (BudgetExhausted, ModelPaused, RunStopped, UnknownRequest, OSError):
                    raise
                except Exception as exc:
                    code = getattr(exc, "code", None) or ("timeout" if "timeout" in type(exc).__name__.lower() else "provider_error")
                    details.update(raw_response_text=raw, finish_reason=finish,
                                   validation_status="failed", validation_errors=[code], error_class=type(exc).__name__)
                    if code in {"timeout", "provider_error"}:
                        details["error_message"] = str(exc)
                        body = getattr(exc, "body", None)
                        if isinstance(body, dict) and isinstance(body.get("usage"), dict):
                            usage = normalize_usage(body["usage"], anthropic=self.anthropic, source="provider_error_body")
                        details["response_metadata"] = {"request_id": getattr(exc, "request_id", None)}
                    if parsed is not None and code != "nonfinite_value":
                        details["parsed_json"] = parsed
                    uncertain = type(exc).__name__ in {"APITimeoutError", "APIConnectionError"} and not usage["usage_available"]
                    requests.append(self.ledger.complete(ticket, redact(usage, self.secret), error=exc,
                                                         details=redact(details, self.secret), unknown=uncertain))
                    if uncertain and self.ledger.unknown_policy != "retry_with_unknown_usage_record":
                        raise UnknownRequest(ticket[0]["request_id"], self.ledger.unknown_policy) from exc
                    status = getattr(exc, "status_code", None)
                    if isinstance(exc, SignalOutputError) and code != "model_refusal" and format_left:
                        format_left -= 1
                        continue
                    if network_left and (status in {408, 409, 429} or isinstance(status, int) and status >= 500
                                         or type(exc).__name__ in {"APIConnectionError", "APITimeoutError"}):
                        network_left -= 1
                        if status == 429 or isinstance(status, int) and status >= 500:
                            if self.ledger.stop_event.wait(retry_delay(exc, attempt)):
                                raise RunStopped("Run stopped during retry backoff") from exc
                        continue
                    raise
                else:
                    originals.update(parsed)
                    details.update(raw_response_text=raw, parsed_json=parsed, validated_signal=accepted, finish_reason=finish,
                                   validation_status="repaired" if repair["repair_reason"] else "accepted", **repair)
                    event = self.ledger.complete(ticket, redact(usage, self.secret), accepted_signal=accepted,
                                                 details=redact(details, self.secret))
                    requests.append({key: event[key] for key in ("signal_type", "prompt_hash", "state_hash",
                        "request_id", "request_count", "request_latency", "structured_output_mode", "total_tokens",
                        "request_settings", "validation_status", "repair_reason", "repair_magnitude")})
                    return accepted

        mode = self.spec.get("generation_mode", "unified_call")
        if mode == "unified_call":
            payload = request("Return a JSON object with A_t_ai as an array of attribute weights summing to one, "
                              "M_t_ai as an option-by-attribute array in [0,1], and Q_t_ai in [0,1].", "unified")
        else:
            attention = request("Return JSON with A_t_ai as an array of attribute weights summing to one.", "attention")
            evaluation = request("Return JSON with M_t_ai as an option-by-attribute array in [0,1].", "evaluation")
            confidence = request("Return JSON with Q_t_ai in [0,1], evaluating these generated signals: " +
                                 json.dumps({"attention": attention, "evaluation": evaluation}), "confidence")
            payload = {**attention, **evaluation, **confidence}
        signal = validate_payload(payload, len(options), len(attributes))
        return AISignal(signal.attention, signal.evaluation, signal.confidence,
                        {"provider": self.kind, "model": self.spec["model_id"], "mode": "live",
                         "_audit": {"prompt_version": "research_v2", "generation_mode": mode,
                                    "model_version": self.spec.get("model_version"),
                                    "original_signal": originals, "validated_signal": payload,
                                    "context_mode": self.context_mode, "state_source": self.state_source,
                                    "dynamic_feedback": self.context_mode != "task_only",
                                    "request_count": sum(event["request_count"] for event in requests),
                                    "requests": requests}}).as_payload()


def create_provider(spec, scenario, config, *, allow_live=False, ledger=None, state_source="questionnaire",
                    replay_records=None):
    provider_type = spec["provider_type"]
    n_options, n_attributes = len(scenario["options"]), len(scenario["attribute_names"])
    if provider_type == "mock":
        provider = MockProvider(AISignal(spec["attention"], spec["evaluation"], spec["confidence"],
                                         {"provider": "mock", "model": "mock", "mode": "mock"}))
    elif provider_type == "replay":
        provider = ReplayProvider(spec["path"], spec["scenario_id"], spec["signal_source_id"], spec["signal_trace_id"],
                                  records=replay_records)
    elif provider_type == "rule":
        from .ai_module import RuleBasedProvider
        provider = RuleBasedProvider(config, scenario)
    elif provider_type in LIVE_TYPES:
        provider = OpenAICompatibleProvider(spec, scenario, allow_live=allow_live, ledger=ledger, state_source=state_source)
    else:
        raise ValueError(f"Unsupported provider type: {provider_type}")
    if "confidence_override" in spec:
        provider = ConfidenceOverride(provider, float(spec["confidence_override"]))
    checked = CheckedProvider(provider, n_options, n_attributes, task_only_context=provider_type in LIVE_TYPES
        and spec.get("context_mode", "task_only") == "task_only")
    if not getattr(config, "signal_noise_enabled", False) and np.isclose(
            getattr(config, "ai_signal_scale", 1.0), 1.0):
        return checked
    provider = checked
    if not np.isclose(getattr(config, "ai_signal_scale", 1.0), 1.0):
        provider = SignalScaleProvider(provider, config.ai_signal_scale)
    if not getattr(config, "signal_noise_enabled", False):
        return provider
    if getattr(config, "signal_noise_distribution", "gaussian") != "gaussian":
        raise ValueError("Unsupported artificial signal noise distribution")
    if not np.isfinite(config.signal_noise_scale) or config.signal_noise_scale < 0:
        raise ValueError("Artificial signal noise scale must be finite and nonnegative")
    return SignalNoiseProvider(provider, config)


def set_request_context(provider, context):
    while provider is not None:
        if isinstance(provider, OpenAICompatibleProvider):
            provider.request_context = context
            return
        provider = getattr(provider, "provider", None)
