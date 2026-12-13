"""Strict signal validation and replay for research workflows."""
from __future__ import annotations

from dataclasses import dataclass, field, replace
import json
import os
from pathlib import Path
import time
from typing import Mapping

import numpy as np

from .research_data import digest
from .rate_limit import wait_for_rate_limit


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
            return validate_payload(payload, self.n_options, self.n_attributes).as_payload()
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


class ConfidenceOverride:
    def __init__(self, provider, confidence):
        self.provider, self.confidence = provider, confidence

    def generate_ai_signals(self, subject_state, round_t):
        payload = dict(self.provider.generate_ai_signals(subject_state, round_t))
        audit = dict(payload.get("_audit", {}))
        audit["confidence_override"] = {"original": payload["Q_t_ai"], "used": self.confidence}
        payload["_audit"] = audit
        payload["Q_t_ai"] = self.confidence
        return payload


class ReplayProvider:
    """Use a distinct exact trace key for every subject, scenario and round."""
    def __init__(self, path, scenario_id, signal_source_id, signal_trace_id):
        self.scenario_id = str(scenario_id)
        self.source_id, self.trace_id = str(signal_source_id), str(signal_trace_id)
        self.records = {}
        with Path(path).open(encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, 1):
                record = json.loads(line)
                key = tuple(str(record[k]) for k in
                            ("subject_id", "scenario_id", "round_t", "signal_source_id", "signal_trace_id"))
                if key in self.records:
                    raise ValueError(f"Duplicate replay key on line {line_number}: {key}")
                signal = {k: record[k] for k in ("A_t_ai", "M_t_ai", "Q_t_ai")}
                if "signal_hash" in record and record["signal_hash"] != digest(signal):
                    raise ValueError(f"Replay signal hash mismatch on line {line_number}")
                self.records[key] = record

    def generate_ai_signals(self, subject_state, round_t):
        key = (str(subject_state["subject_id"]), self.scenario_id, str(round_t), self.source_id, self.trace_id)
        if key not in self.records:
            raise KeyError(f"Missing replay signal: {key}")
        record = self.records[key]
        if record.get("status", "success") != "success":
            raise ValueError(f"Replay signal is not successful: {key}")
        return {"A_t_ai": record["A_t_ai"], "M_t_ai": record["M_t_ai"], "Q_t_ai": record["Q_t_ai"],
                "provider": record.get("provider", "unknown"), "model": record.get("model", "unknown"),
                "mode": "replay", "signal_source_id": self.source_id, "signal_trace_id": self.trace_id,
                "_audit": {"replay_metadata": record.get("metadata", {}),
                           "signal_hash": digest({k: record[k] for k in ("A_t_ai", "M_t_ai", "Q_t_ai")})}}


class OpenAICompatibleProvider:
    """Explicit model and endpoint, with unified JSON signals and no fallback."""
    def __init__(self, spec, scenario, *, allow_live):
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
        self.client = OpenAI(api_key=key, base_url=spec["base_url"],
                             timeout=float(spec.get("timeout", 60)), max_retries=int(spec.get("max_retries", 2)))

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
            wait_for_rate_limit(
                self.spec["base_url"] + "/" + self.spec["model_id"],
                self.spec.get("requests_per_minute"))
            started = time.monotonic()
            request_options = {"model": self.spec["model_id"],
                "messages": [{"role": "user", "content": prompt}],
                "temperature": float(self.spec.get("temperature", .2)),
                "response_format": {"type": "json_object"}}
            for name in ("top_p", "max_tokens", "seed"):
                if name in self.spec:
                    request_options[name] = self.spec[name]
            response = self.client.chat.completions.create(**request_options)
            raw = response.choices[0].message.content
            if raw is None:
                raise ValueError("Provider returned empty content")
            usage = response.usage.model_dump() if response.usage is not None else None
            requests.append({"signal_type": signal_type, "prompt_hash": digest(prompt), "raw_text": raw,
                             "latency_seconds": time.monotonic() - started, "usage": usage})
            return json.loads(raw)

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
                        {"provider": "openai_compatible", "model": self.spec["model_id"], "mode": "live",
                         "_audit": {"prompt_version": "research_v1", "generation_mode": mode,
                                    "request_count": len(requests), "requests": requests}}).as_payload()


def create_provider(spec, scenario, config, *, allow_live=False):
    provider_type = spec["provider_type"]
    n_options, n_attributes = len(scenario["options"]), len(scenario["attribute_names"])
    if provider_type == "mock":
        provider = MockProvider(AISignal(spec["attention"], spec["evaluation"], spec["confidence"],
                                         {"provider": "mock", "model": "mock", "mode": "mock"}))
    elif provider_type == "replay":
        provider = ReplayProvider(spec["path"], spec["scenario_id"], spec["signal_source_id"], spec["signal_trace_id"])
    elif provider_type == "rule":
        from .ai_module import RuleBasedProvider
        provider = RuleBasedProvider(config, scenario)
    elif provider_type == "openai_compatible":
        provider = OpenAICompatibleProvider(spec, scenario, allow_live=allow_live)
    elif provider_type in {"deepseek", "minimax_openai", "minimax_anthropic"}:
        if not allow_live:
            raise PermissionError("Live provider requires explicit --allow-live authorization")
        from .ai_module import DeepSeekProvider, MiniMaxOpenAIProvider, MiniMaxAnthropicProvider
        for key in ("model_id", "base_url", "api_key_env"):
            if not isinstance(spec.get(key), str) or not spec[key].strip():
                raise ValueError(f"Missing provider field: {key}")
        api_key = os.environ.get(spec["api_key_env"])
        if not api_key:
            raise ValueError(f"Missing provider environment variable: {spec['api_key_env']}")
        config = replace(config, **{f"{provider_type}_api_key": api_key,
                                   f"{provider_type}_base_url": spec["base_url"],
                                   f"{provider_type}_model": spec["model_id"],
                                   "llm_requests_per_minute": spec.get("requests_per_minute")})
        provider = {"deepseek": DeepSeekProvider, "minimax_openai": MiniMaxOpenAIProvider,
                    "minimax_anthropic": MiniMaxAnthropicProvider}[provider_type](config, scenario)
    else:
        raise ValueError(f"Unsupported provider type: {provider_type}")
    if "confidence_override" in spec:
        provider = ConfidenceOverride(provider, float(spec["confidence_override"]))
    checked = CheckedProvider(provider, n_options, n_attributes, task_only_context=provider_type in
        {"openai_compatible", "deepseek", "minimax_openai", "minimax_anthropic"}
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
