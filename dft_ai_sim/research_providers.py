"""Strict signal validation and replay for research workflows."""
from __future__ import annotations

from dataclasses import dataclass, field
import json
import os
from typing import Mapping
from urllib.parse import urlsplit

import numpy as np

from .research_data import digest
from .rate_limit import wait_for_rate_limit
from .token_budget import BudgetExhausted, RequestLedger, normalize_usage

LIVE_TYPES = {"openai_compatible", "deepseek", "minimax_openai", "minimax_anthropic", "anthropic_compatible"}
SIGNAL_KEYS = ("A_t_ai", "M_t_ai", "Q_t_ai")


def check_context(spec, state_source):
    mode = spec.get("context_mode", "task_only")
    endpoint = urlsplit(spec["base_url"])
    if endpoint.username or endpoint.password or endpoint.query or endpoint.fragment or not endpoint.hostname:
        raise ValueError("Invalid provider endpoint")
    if mode == "local_closed_loop":
        if endpoint.scheme not in {"http", "https"} or endpoint.hostname not in {"127.0.0.1", "::1"} or not spec.get("allow_local_state"):
            raise ValueError("Local state requires explicit permission and a literal loopback endpoint")
    elif endpoint.scheme != "https":
        raise ValueError("External research endpoints require HTTPS")
    if mode in {"synthetic_state", "synthetic_closed_loop"} and state_source != "synthetic":
        raise ValueError("External state feedback requires synthetic data")
    return mode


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
        except BudgetExhausted:
            raise
        except Exception as exc:
            raise SignalProviderError(type(exc).__name__, getattr(exc, "status_code", None)) from exc


class SignalProviderError(RuntimeError):
    """A provider request or its signal validation failed."""

    def __init__(self, error_type, status_code=None):
        super().__init__(error_type)
        self.provider_error_type = error_type
        self.status_code = status_code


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
        if key not in self.records:
            raise KeyError(f"Missing replay signal: {key}")
        record = self.records[key]
        if record.get("generation_status", record.get("status", "success")) != "success":
            raise ValueError(f"Replay signal is not successful: {key}")
        return {"A_t_ai": record["A_t_ai"], "M_t_ai": record["M_t_ai"], "Q_t_ai": record["Q_t_ai"],
                "provider": record.get("provider_type", record.get("provider", "unknown")),
                "model": record.get("model_id", record.get("model", "unknown")),
                "mode": "replay", "signal_source_id": self.source_id, "signal_trace_id": self.trace_id,
                "_audit": {"replay_metadata": {key: record.get(key) for key in
                           ("capture_protocol", "source_condition", "context_mode", "prompt_version", "original_decision_round")},
                           "signal_hash": digest({k: record[k] for k in ("A_t_ai", "M_t_ai", "Q_t_ai")})}}


class OpenAICompatibleProvider:
    """Explicit model and endpoint, with unified JSON signals and no fallback."""
    def __init__(self, spec, scenario, *, allow_live, ledger=None, state_source="questionnaire"):
        if not allow_live:
            raise PermissionError("Live provider requires explicit --allow-live authorization")
        from openai import OpenAI
        for field_name in ("model_id", "base_url", "api_key_env"):
            if not isinstance(spec.get(field_name), str) or not spec[field_name].strip():
                raise ValueError(f"Missing provider field: {field_name}")
        key = os.environ.get(spec["api_key_env"])
        if not key:
            raise ValueError(f"Missing provider environment variable: {spec['api_key_env']}")
        self.spec, self.scenario = dict(spec), scenario
        self.kind = spec.get("provider_type", "openai_compatible")
        self.context_mode = check_context(spec, state_source)
        self.state_source = state_source
        self.ledger = ledger or RequestLedger()
        self.request_context = {}
        self.anthropic = self.kind in {"minimax_anthropic", "anthropic_compatible"}
        kwargs = {"api_key": key, "base_url": spec["base_url"],
                  "timeout": float(spec.get("timeout", 60)), "max_retries": 0}
        if self.context_mode == "local_closed_loop":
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
        state = {key: np.asarray(subject_state[key]).tolist() for key in
                 ("attribute_profile", "W_t_h", "M_t_h", "P_t_h", "U_t_h")}
        context = json.dumps({"options": self.scenario["options"], "attributes": attributes, "state": state},
                             ensure_ascii=False)
        requests = []

        def request(instruction, signal_type):
            prompt = instruction + " Use the option and attribute order given. Data: " + context
            capability = self.spec.get("capabilities", {})
            request_options = {"model": self.spec["model_id"],
                               "messages": [{"role": "user", "content": prompt}]}
            omitted = []
            if capability.get("response_format", not self.anthropic) and not self.anthropic:
                request_options["response_format"] = {"type": "json_object"}
            else:
                omitted.append("response_format")
            for name in ("temperature", "top_p", "max_tokens", "seed", "reasoning_effort"):
                if name in self.spec and capability.get(name, not self.anthropic or name not in {"seed", "reasoning_effort"}):
                    request_options[name] = self.spec[name]
                elif name in self.spec:
                    omitted.append(name)
            if self.anthropic:
                request_options.setdefault("max_tokens", 200)
                if "thinking" in self.spec:
                    request_options["thinking"] = self.spec["thinking"]
            audit = {"prompt_hash": digest(prompt), "request_settings": {k: v for k, v in request_options.items()
                     if k != "messages"}, "omitted_options": omitted}
            identity = {**self.request_context, **audit, "round_t": round_t}
            cache_key = digest([self.kind, self.spec["base_url"], signal_type, identity]) if self.ledger.path else None
            if cache_key in self.ledger.cache:
                event = self.ledger.cache[cache_key]
                requests.append({**audit, "signal_type": signal_type, "reused_attempt": event["attempt"],
                                 "request_count": 0, "request_latency": 0.0})
                return event["accepted_signal"]
            for attempt in range(self.spec.get("max_retries", 2) + 1):
                wait_for_rate_limit(self.spec["base_url"] + "/" + self.spec["model_id"], self.spec.get("requests_per_minute"))
                budget_spec = {k: v for k, v in self.spec.items() if k != "max_tokens"}
                if "max_tokens" in request_options:
                    budget_spec["max_tokens"] = request_options["max_tokens"]
                input_floor = len(prompt.encode("utf-8")) + 64 if self.ledger.settings.get("strict") else 0
                ticket = self.ledger.reserve({**identity, "cache_key": cache_key}, budget_spec,
                                             signal_type, attempt, input_floor=input_floor)
                usage = normalize_usage(None, anthropic=self.anthropic)
                try:
                    if self.anthropic:
                        response = self.client.messages.create(**request_options)
                        raw = "".join(block.text for block in response.content if block.type == "text")
                    else:
                        response = self.client.chat.completions.create(**request_options)
                        raw = response.choices[0].message.content
                    usage = normalize_usage(response.usage.model_dump() if response.usage is not None else None,
                                            anthropic=self.anthropic)
                    parsed = json.loads(raw or "")
                    keys = {"attention": {"A_t_ai"}, "evaluation": {"M_t_ai"}, "confidence": {"Q_t_ai"},
                            "unified": set(SIGNAL_KEYS)}[signal_type]
                    if not isinstance(parsed, dict) or set(parsed) != keys:
                        raise ValueError("Provider returned unexpected JSON fields")
                    if signal_type == "unified":
                        validate_payload(parsed, len(options), len(attributes))
                    elif signal_type == "attention":
                        validate_payload({**parsed, "M_t_ai": np.full((len(options), len(attributes)), .5),
                                          "Q_t_ai": .5}, len(options), len(attributes))
                    elif signal_type == "evaluation":
                        validate_payload({**parsed, "A_t_ai": np.full(len(attributes), 1 / len(attributes)),
                                          "Q_t_ai": .5}, len(options), len(attributes))
                    elif type(parsed["Q_t_ai"]) not in (int, float) or not 0 <= parsed["Q_t_ai"] <= 1:
                        raise ValueError("Invalid confidence signal")
                except Exception as exc:
                    requests.append(self.ledger.complete(ticket, usage, error=exc))
                    status = getattr(exc, "status_code", None)
                    if attempt == self.spec.get("max_retries", 2) or not (status in {408, 409, 429} or
                            isinstance(status, int) and status >= 500 or type(exc).__name__ in {"APIConnectionError", "APITimeoutError"}):
                        raise
                else:
                    event = self.ledger.complete(ticket, usage, accepted_signal=parsed)
                    requests.append({key: value for key, value in event.items() if key != "accepted_signal"})
                    return parsed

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
