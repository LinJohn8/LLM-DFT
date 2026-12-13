from __future__ import annotations

from collections import deque
import json
import re
import threading
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from .config import ATTRIBUTE_NAMES, get_scenario_matrix
from .rate_limit import wait_for_rate_limit


_LLM_SEMAPHORE_LOCK = threading.Lock()
_LLM_SEMAPHORE_POOL: Dict[str, Tuple[int, threading.BoundedSemaphore]] = {}
_RUNTIME_EVENT_LOCK = threading.Lock()
_RUNTIME_EVENTS = deque(maxlen=5000)


def _push_runtime_event(event: Dict[str, object]) -> None:
    with _RUNTIME_EVENT_LOCK:
        _RUNTIME_EVENTS.append(dict(event))


def pop_runtime_events(max_items: int = 100) -> List[Dict[str, object]]:
    if max_items <= 0:
        return []
    out: List[Dict[str, object]] = []
    with _RUNTIME_EVENT_LOCK:
        n = min(max_items, len(_RUNTIME_EVENTS))
        for _ in range(n):
            out.append(_RUNTIME_EVENTS.popleft())
    return out


def clear_runtime_events() -> None:
    with _RUNTIME_EVENT_LOCK:
        _RUNTIME_EVENTS.clear()


def _is_waitable_llm_exception(exc: Exception) -> bool:
    """
    判断是否为“应等待后重试”的错误：
    - 限流/并发超限/429
    - 临时网络波动/超时/服务忙
    """
    text = str(exc).lower()
    keywords = [
        "429",
        "rate limit",
        "too many requests",
        "concurrency",
        "try again later",
        "temporarily unavailable",
        "service unavailable",
        "timeout",
        "timed out",
        "connection reset",
        "overloaded",
        "quota exceeded",
    ]
    return any(k in text for k in keywords)


def _get_provider_semaphore(provider_key: str, limit: int) -> threading.BoundedSemaphore:
    key = f"{provider_key}:{int(limit)}"
    with _LLM_SEMAPHORE_LOCK:
        item = _LLM_SEMAPHORE_POOL.get(key)
        if item is not None:
            return item[1]
        sem = threading.BoundedSemaphore(int(limit))
        _LLM_SEMAPHORE_POOL[key] = (int(limit), sem)
        return sem


def _normalize_nonnegative(vec: np.ndarray) -> np.ndarray:
    vec = np.clip(np.asarray(vec, dtype=float), 0.0, None)
    total = float(vec.sum())
    if total <= 0:
        return np.ones_like(vec) / len(vec)
    return vec / total


def _clip01(value: float) -> float:
    return float(np.clip(float(value), 0.0, 1.0))


def _extract_json_block(text: str) -> str:
    """Extract the first balanced JSON object from model output."""
    start = text.find("{")
    if start < 0:
        raise ValueError("No JSON object start found.")

    depth = 0
    for idx in range(start, len(text)):
        ch = text[idx]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start : idx + 1]

    raise ValueError("No balanced JSON object found.")


def _safe_json_loads(text: str) -> Dict[str, object]:
    candidates = [text]

    fenced = re.sub(r"^```(?:json)?", "", text.strip(), flags=re.IGNORECASE).strip()
    fenced = re.sub(r"```$", "", fenced).strip()
    if fenced != text:
        candidates.append(fenced)

    try:
        candidates.append(_extract_json_block(text))
    except Exception:
        pass

    for cand in candidates:
        try:
            obj = json.loads(cand)
            if isinstance(obj, dict):
                return obj
        except Exception:
            continue

    raise ValueError("Failed to parse model output into JSON object.")


def _first_float_in_text(text: str) -> float | None:
    match = re.search(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", text)
    if match:
        try:
            return float(match.group(0))
        except Exception:
            return None
    return None


def _canonical_name(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


def _format_options_text(scenario_config: Dict[str, object]) -> str:
    lines: List[str] = []
    for option in scenario_config.get("options", []):
        lines.append(f"{option['name']}: {option.get('description', '')}")
    return "\n".join(lines)


def _load_prompt_template(filename: str) -> str:
    path = Path(__file__).resolve().parent / "prompts" / filename
    if not path.exists():
        raise FileNotFoundError(f"Prompt template not found: {path}")
    return path.read_text(encoding="utf-8")


def _fill_prompt(template: str, replacements: Dict[str, str]) -> str:
    out = template
    for k, v in replacements.items():
        out = out.replace("{" + k + "}", v)
    return out


# -----------------------------
# Rule-based implementations
# -----------------------------

def _rule_generate_ai_attribute_salience(
    subject_state: Dict[str, object],
    scenario_config: Dict[str, object],
    round_t: int,
    config,
) -> np.ndarray:
    _, _, scenario_matrix = get_scenario_matrix(scenario_config)
    profile = np.asarray(subject_state["attribute_profile"], dtype=float)
    uncertainty_attr = np.asarray(subject_state["U_t_h"], dtype=float).mean(axis=0)
    w_t = np.asarray(subject_state["W_t_h"], dtype=float)
    p_t = np.asarray(subject_state["P_t_h"], dtype=float)

    # Operationalization: 通过“个体短板 + 方案可分性 + 当前不确定性 + 竞争焦点”
    # 构造方向性 salience（不改 DFT 主机制，仅增强 AI signal 质量）。
    profile_need_signal = 1.0 - profile
    scenario_dispersion_signal = scenario_matrix.std(axis=0)

    # 取当前最竞争的两个选项，聚焦其分歧属性。
    if len(p_t) >= 2:
        top2 = np.argsort(p_t)[-2:]
        competition_focus_signal = np.abs(scenario_matrix[top2[1]] - scenario_matrix[top2[0]])
    else:
        competition_focus_signal = np.zeros_like(profile_need_signal)

    # 随轮次从“探索”过渡到“聚焦”：保留少量当前注意惯性，避免跳变过猛。
    explore_weight = float(config.ai_salience_round_decay ** max(round_t - 1, 0))
    directional = (
        0.38 * profile_need_signal
        + 0.27 * scenario_dispersion_signal
        + 0.20 * uncertainty_attr
        + 0.15 * competition_focus_signal
    )
    directional = _normalize_nonnegative(directional)

    salience = (1.0 - 0.25 * explore_weight) * directional + 0.25 * explore_weight * w_t
    return _normalize_nonnegative(salience)


def _rule_generate_ai_option_scores(
    subject_state: Dict[str, object],
    scenario_config: Dict[str, object],
    round_t: int,
    config,
) -> np.ndarray:
    _, _, scenario_matrix = get_scenario_matrix(scenario_config)
    profile = np.asarray(subject_state["attribute_profile"], dtype=float)
    w_t_h = np.asarray(subject_state["W_t_h"], dtype=float)
    p_t_h = np.asarray(subject_state["P_t_h"], dtype=float)
    u_t_h = np.asarray(subject_state["U_t_h"], dtype=float)

    # 个体化 reference：同时考虑方案模板、个体画像、当前注意结构。
    profile_row = profile.reshape(1, -1)
    attn_weighted_profile = np.clip(profile_row + 0.10 * (w_t_h.reshape(1, -1) - 0.2), 0.0, 1.0)
    m_ai = 0.62 * scenario_matrix + 0.28 * attn_weighted_profile + 0.10 * profile_row

    leading_option = int(np.argmax(p_t_h))
    reinforce_strength = min(0.12, 0.025 * round_t)
    m_ai[leading_option] = np.clip(m_ai[leading_option] + reinforce_strength * w_t_h, 0.0, 1.0)

    # 不确定性高的属性上，轻微回归方案模板，降低过拟合个体噪声。
    u_attr = np.clip(u_t_h.mean(axis=0), 0.0, 1.0)
    shrink = 0.12 * u_attr.reshape(1, -1)
    m_ai = (1.0 - shrink) * m_ai + shrink * scenario_matrix

    return np.clip(m_ai, 0.0, 1.0)


def _rule_generate_ai_confidence(
    subject_state: Dict[str, object],
    scenario_config: Dict[str, object],
    round_t: int,
    config,
) -> float:
    """
    论文对齐说明:
    - 只保留单一 Q_t_ai 变量。
    - Q_t_ai 的语义是“谨慎审核者视角下，本轮AI输出的可采信程度”。
    - 不再单独生成 Cred_t_ai，也不构造 Q_eff_t。
    """
    a_t_ai = np.asarray(subject_state.get("A_t_ai"), dtype=float)
    m_t_ai = np.asarray(subject_state.get("M_t_ai"), dtype=float)
    if a_t_ai.size == 0 or m_t_ai.size == 0:
        a_t_ai = _rule_generate_ai_attribute_salience(subject_state, scenario_config, round_t, config)
        m_t_ai = _rule_generate_ai_option_scores(subject_state, scenario_config, round_t, config)

    score = 1.0

    salience_sum_error = abs(float(a_t_ai.sum()) - 1.0)
    score -= min(0.25, salience_sum_error * 2.0)

    if (m_t_ai < 0.0).any() or (m_t_ai > 1.0).any():
        score -= 0.35

    utilities = m_t_ai @ a_t_ai
    if len(utilities) > 1:
        margin = float(np.sort(utilities)[-1] - np.sort(utilities)[-2])
    else:
        margin = float(utilities[0])

    # 区分度过低时，审核者会降低采信分。
    if margin < 0.05:
        score -= 0.20

    ai_history = subject_state.get("ai_history", [])
    if ai_history:
        prev = np.asarray(ai_history[-1], dtype=float)
        jump = float(np.mean(np.abs(m_t_ai - prev)))
        if jump > 0.25:
            score -= 0.20

    avg_human_uncertainty = float(np.asarray(subject_state["U_t_h"], dtype=float).mean())
    score *= (1.0 - 0.15 * avg_human_uncertainty)

    score = max(0.0, min(1.0, score))
    return float(score)


# -----------------------------
# Provider abstraction
# -----------------------------


class BaseAIProvider(ABC):
    def __init__(self, config, scenario_config: Dict[str, object]) -> None:
        self.config = config
        self.scenario_config = scenario_config
        self.option_names, self.attribute_names, _ = get_scenario_matrix(scenario_config)

    @property
    @abstractmethod
    def provider_name(self) -> str:
        raise NotImplementedError

    @property
    @abstractmethod
    def model_name(self) -> str:
        raise NotImplementedError

    @property
    def mode_name(self) -> str:
        return "rule"

    @abstractmethod
    def _generate_attribute_salience(
        self, subject_state: Dict[str, object], round_t: int
    ) -> Tuple[np.ndarray, Dict[str, object]]:
        raise NotImplementedError

    @abstractmethod
    def _generate_option_scores(
        self, subject_state: Dict[str, object], round_t: int
    ) -> Tuple[np.ndarray, Dict[str, object]]:
        raise NotImplementedError

    @abstractmethod
    def _generate_confidence(
        self,
        subject_state: Dict[str, object],
        round_t: int,
        a_t_ai: np.ndarray,
        m_t_ai: np.ndarray,
    ) -> Tuple[float, Dict[str, object]]:
        raise NotImplementedError

    def _apply_signal_stability(
        self,
        a_t_ai: np.ndarray,
        m_t_ai: np.ndarray,
        q_t_ai: float,
        subject_state: Dict[str, object],
        round_t: int,
    ) -> Tuple[np.ndarray, np.ndarray, float, Dict[str, object]]:
        """
        Apply optional stable/volatile AI signal treatment.

        This belongs to experimental design. It changes AI signal volatility
        before the signals enter the fixed DFT update equations.
        """
        mode = str(getattr(self.config, "ai_signal_stability_mode", "stable")).strip().lower()
        if mode != "volatile":
            return (
                _normalize_nonnegative(a_t_ai),
                np.clip(m_t_ai, 0.0, 1.0),
                _clip01(q_t_ai),
                {"ai_signal_stability_mode": "stable"},
            )

        subject_id = subject_state.get("subject_id", 0) or 0
        try:
            sid = int(subject_id)
        except (TypeError, ValueError):
            import hashlib
            sid = int.from_bytes(hashlib.sha256(str(subject_id).encode("utf-8")).digest()[:8], "big")
        seed = (int(getattr(self.config, "random_seed", 42)) + sid * 1009 + int(round_t) * 9173
                + int(getattr(self.config, "sampling_batch_id", 0)) * 2971
                + int(getattr(self.config, "replicate_id", 0)) * 7919)
        rng = np.random.default_rng(seed)

        sal_noise = float(getattr(self.config, "ai_volatile_salience_noise", 0.10))
        eval_noise = float(getattr(self.config, "ai_volatile_evaluation_noise", 0.08))
        conf_noise = float(getattr(self.config, "ai_volatile_confidence_noise", 0.08))

        a_new = _normalize_nonnegative(np.asarray(a_t_ai, dtype=float) + rng.normal(0.0, sal_noise, size=len(a_t_ai)))
        m_new = np.clip(np.asarray(m_t_ai, dtype=float) + rng.normal(0.0, eval_noise, size=np.asarray(m_t_ai).shape), 0.0, 1.0)
        q_new = _clip01(float(q_t_ai) + float(rng.normal(0.0, conf_noise)))
        return (
            a_new,
            m_new,
            q_new,
            {
                "ai_signal_stability_mode": "volatile",
                "salience_noise": sal_noise,
                "evaluation_noise": eval_noise,
                "confidence_noise": conf_noise,
            },
        )

    def generate_ai_signals(self, subject_state: Dict[str, object], round_t: int) -> Dict[str, object]:
        a_t_ai, audit_sal = self._generate_attribute_salience(subject_state, round_t)
        m_t_ai, audit_scores = self._generate_option_scores(subject_state, round_t)
        q_t_ai, audit_conf = self._generate_confidence(subject_state, round_t, a_t_ai, m_t_ai)
        a_t_ai, m_t_ai, q_t_ai, audit_stability = self._apply_signal_stability(
            a_t_ai, m_t_ai, q_t_ai, subject_state, round_t
        )
        return {
            "A_t_ai": np.asarray(a_t_ai, dtype=float),
            "M_t_ai": np.asarray(m_t_ai, dtype=float),
            "Q_t_ai": float(q_t_ai),
            "provider": self.provider_name,
            "model": self.model_name,
            "mode": self.mode_name,
            "prompt_version": getattr(self.config, "prompt_version", "v1"),
            "fallback_used": False,
            "_audit": {
                "attribute_salience": audit_sal,
                "option_scores": audit_scores,
                "confidence": audit_conf,
                "signal_stability": audit_stability,
            },
        }


class RuleBasedProvider(BaseAIProvider):
    @property
    def provider_name(self) -> str:
        return "rule_based"

    @property
    def model_name(self) -> str:
        return "rule_engine"

    def _generate_attribute_salience(
        self, subject_state: Dict[str, object], round_t: int
    ) -> Tuple[np.ndarray, Dict[str, object]]:
        value = _rule_generate_ai_attribute_salience(subject_state, self.scenario_config, round_t, self.config)
        return value, {"source": "rule"}

    def _generate_option_scores(
        self, subject_state: Dict[str, object], round_t: int
    ) -> Tuple[np.ndarray, Dict[str, object]]:
        value = _rule_generate_ai_option_scores(subject_state, self.scenario_config, round_t, self.config)
        return value, {"source": "rule"}

    def _generate_confidence(
        self,
        subject_state: Dict[str, object],
        round_t: int,
        a_t_ai: np.ndarray,
        m_t_ai: np.ndarray,
    ) -> Tuple[float, Dict[str, object]]:
        temp_state = dict(subject_state)
        temp_state["A_t_ai"] = a_t_ai
        temp_state["M_t_ai"] = m_t_ai
        value = _rule_generate_ai_confidence(temp_state, self.scenario_config, round_t, self.config)
        return value, {"source": "rule"}


class LLMProviderBase(BaseAIProvider, ABC):
    @property
    def mode_name(self) -> str:
        return "llm"

    def _render_prompt(self, filename: str, replacements: Dict[str, str]) -> str:
        template = _load_prompt_template(filename)
        return _fill_prompt(template, replacements)

    @abstractmethod
    def _send_prompt(self, prompt_text: str) -> Dict[str, object]:
        """Return dict with keys: text, token_usage(optional)."""
        raise NotImplementedError

    def _effective_temperature(self) -> float:
        base = float(getattr(self.config, "llm_temperature", 0.2))
        if str(getattr(self.config, "ai_signal_stability_mode", "stable")).strip().lower() == "volatile":
            return float(np.clip(base + 0.35, 0.0, 1.2))
        return base

    def _emit_runtime_event(
        self,
        llm_context: Dict[str, object] | None,
        status: str,
        attempt: int,
        text: str = "",
        detail: str = "",
    ) -> None:
        ctx = llm_context or {}
        preview = str(text).replace("\r", " ").replace("\n", " ").strip()[:220]
        detail_preview = str(detail).replace("\r", " ").replace("\n", " ").strip()[:220]
        _push_runtime_event(
            {
                "ts": time.strftime("%H:%M:%S"),
                "provider": self.provider_name,
                "model": self.model_name,
                "subject_id": ctx.get("subject_id", ""),
                "round_t": ctx.get("round_t", ""),
                "signal": ctx.get("signal", ""),
                "status": status,
                "attempt": attempt,
                "text": preview,
                "detail": detail_preview,
            }
        )

    def _call_llm_with_retry(
        self,
        prompt_text: str,
        llm_context: Dict[str, object] | None = None,
    ) -> Dict[str, object]:
        max_retries = int(max(0, self.config.llm_max_retries))
        backoff = float(max(0.0, self.config.llm_retry_backoff_sec))
        wait_floor = float(max(0.0, getattr(self.config, "llm_rate_limit_wait_sec", 0.0)))
        concurrency_limit = int(max(1, getattr(self.config, "llm_max_concurrency", 5)))
        semaphore = _get_provider_semaphore(self.provider_name, concurrency_limit)

        last_exc: Exception | None = None
        for attempt in range(max_retries + 1):
            # provider 级并发令牌，超出上限的请求在此等待。
            semaphore.acquire()
            try:
                wait_for_rate_limit(
                    self.provider_name, getattr(self.config, "llm_requests_per_minute", None)
                )
                payload = self._send_prompt(prompt_text)
                payload["attempt"] = attempt + 1
                self._emit_runtime_event(
                    llm_context=llm_context,
                    status="success",
                    attempt=attempt + 1,
                    text=str(payload.get("text", "")),
                )
                return payload
            except Exception as exc:
                last_exc = exc
                waitable = _is_waitable_llm_exception(exc)
                if attempt >= max_retries:
                    self._emit_runtime_event(
                        llm_context=llm_context,
                        status="failed",
                        attempt=attempt + 1,
                        detail=str(exc),
                    )
                    break
                sleep_sec = backoff * (attempt + 1) if backoff > 0 else 0.0
                if waitable:
                    sleep_sec = max(sleep_sec, wait_floor)
                self._emit_runtime_event(
                    llm_context=llm_context,
                    status="retry_wait" if waitable else "retry",
                    attempt=attempt + 1,
                    detail=f"{exc} | sleep={sleep_sec:.2f}s",
                )
                if sleep_sec > 0:
                    time.sleep(sleep_sec)
            finally:
                semaphore.release()

        raise RuntimeError(f"LLM call failed after retries: {last_exc}")

    def _parse_salience(self, raw_text: str) -> np.ndarray:
        data = _safe_json_loads(raw_text)
        values = []
        for attr in self.attribute_names:
            values.append(float(data.get(attr, 0.0)))
        return _normalize_nonnegative(np.asarray(values, dtype=float))

    def _parse_option_scores(self, raw_text: str) -> np.ndarray:
        data = _safe_json_loads(raw_text)
        if not isinstance(data, dict):
            raise ValueError("Option scores output must be JSON object.")

        attr_lookup = {_canonical_name(name): name for name in self.attribute_names}

        matrix = np.full((len(self.option_names), len(self.attribute_names)), 0.5, dtype=float)
        missing_options: List[str] = []
        invalid_attributes: List[str] = []

        # Strictly reconstruct matrix in scenario option order. Extra keys are ignored;
        # missing exact option names trigger fallback so non-default scenarios stay safe.
        for i, option_name in enumerate(self.option_names):
            attr_obj = data.get(option_name)
            if attr_obj is None:
                missing_options.append(option_name)
                continue
            if not isinstance(attr_obj, dict):
                missing_options.append(option_name)
                continue

            for raw_attr, score in attr_obj.items():
                canon_attr = _canonical_name(raw_attr)
                if canon_attr not in attr_lookup:
                    invalid_attributes.append(str(raw_attr))
                    continue
                attr_name = attr_lookup[canon_attr]
                k = self.attribute_names.index(attr_name)
                matrix[i, k] = _clip01(float(score))

        if missing_options:
            raise ValueError(
                "Missing exact option score keys: "
                + ", ".join(missing_options)
                + f". Expected exact keys: {self.option_names}"
            )
        self._last_option_score_warnings = {
            "extra_option_keys": [k for k in data.keys() if k not in self.option_names],
            "invalid_attributes": invalid_attributes,
        }
        return np.clip(matrix, 0.0, 1.0)

    def _parse_scalar(self, raw_text: str, preferred_key: str) -> float:
        try:
            data = _safe_json_loads(raw_text)
            if preferred_key in data:
                return _clip01(float(data[preferred_key]))
        except Exception:
            pass

        val = _first_float_in_text(raw_text)
        if val is None:
            raise ValueError(f"No numeric value found for {preferred_key}.")
        return _clip01(val)

    def _format_state_jsons(self, subject_state: Dict[str, object]) -> Dict[str, str]:
        profile = np.asarray(subject_state["attribute_profile"], dtype=float)
        w_t_h = np.asarray(subject_state["W_t_h"], dtype=float)
        p_t_h = np.asarray(subject_state["P_t_h"], dtype=float)
        u_t_h = np.asarray(subject_state["U_t_h"], dtype=float)
        return {
            "subject_profile": json.dumps(
                {self.attribute_names[i]: float(profile[i]) for i in range(len(self.attribute_names))},
                ensure_ascii=False,
            ),
            "current_W": json.dumps(
                {self.attribute_names[i]: float(w_t_h[i]) for i in range(len(self.attribute_names))},
                ensure_ascii=False,
            ),
            "current_U": json.dumps(
                {self.attribute_names[i]: float(u_t_h[:, i].mean()) for i in range(len(self.attribute_names))},
                ensure_ascii=False,
            ),
            "current_P": json.dumps(
                {self.option_names[i]: float(p_t_h[i]) for i in range(len(self.option_names))},
                ensure_ascii=False,
            ),
        }

    def _parse_unified_signals(self, raw_text: str) -> Tuple[np.ndarray, np.ndarray, float]:
        data = _safe_json_loads(raw_text)
        if not isinstance(data, dict):
            raise ValueError("Unified output must be a JSON object.")

        sal_obj = data.get("A_t_ai", {})
        if not isinstance(sal_obj, dict):
            raise ValueError("A_t_ai must be a JSON object.")
        a_t_ai = _normalize_nonnegative(
            np.asarray([float(sal_obj.get(attr, 0.0)) for attr in self.attribute_names], dtype=float)
        )

        m_obj = data.get("M_t_ai", {})
        if not isinstance(m_obj, dict):
            raise ValueError("M_t_ai must be a JSON object.")
        m_t_ai = self._parse_option_scores(json.dumps(m_obj, ensure_ascii=False))

        q_raw = data.get("Q_t_ai", data.get("confidence", np.nan))
        q_t_ai = _clip01(float(q_raw))
        return a_t_ai, m_t_ai, q_t_ai

    def _generate_unified_signals(
        self, subject_state: Dict[str, object], round_t: int
    ) -> Tuple[np.ndarray, np.ndarray, float, Dict[str, object]]:
        state_jsons = self._format_state_jsons(subject_state)
        prompt = self._render_prompt(
            "unified_signals_prompt.md",
            {
                "options_text": _format_options_text(self.scenario_config),
                "option_names_json": json.dumps(self.option_names, ensure_ascii=False),
                **state_jsons,
            },
        )
        llm_context = {
            "subject_id": subject_state.get("subject_id", ""),
            "round_t": round_t,
            "signal": "unified_signals",
        }
        resp = self._call_llm_with_retry(prompt, llm_context=llm_context)
        raw_text = str(resp.get("text", ""))
        try:
            a_t_ai, m_t_ai, q_t_ai = self._parse_unified_signals(raw_text)
        except Exception as exc:
            self._emit_runtime_event(
                llm_context=llm_context,
                status="parse_error",
                attempt=int(resp.get("attempt", 1)),
                text=raw_text,
                detail=str(exc),
            )
            raise ValueError(f"LLM unified signal parse error: {exc}. raw={raw_text[:400]}") from exc
        return a_t_ai, m_t_ai, q_t_ai, {
            "prompt_file": "unified_signals_prompt.md",
            "prompt_text": prompt,
            "raw_text": raw_text,
            "attempt": resp.get("attempt", 1),
            "token_usage": resp.get("token_usage", {}),
            "warnings": getattr(self, "_last_option_score_warnings", {}),
        }

    def generate_ai_signals(self, subject_state: Dict[str, object], round_t: int) -> Dict[str, object]:
        if str(getattr(self.config, "llm_generation_mode", "split_calls")).strip().lower() == "unified_call":
            a_t_ai, m_t_ai, q_t_ai, audit_unified = self._generate_unified_signals(subject_state, round_t)
            a_t_ai, m_t_ai, q_t_ai, audit_stability = self._apply_signal_stability(
                a_t_ai, m_t_ai, q_t_ai, subject_state, round_t
            )
            return {
                "A_t_ai": np.asarray(a_t_ai, dtype=float),
                "M_t_ai": np.asarray(m_t_ai, dtype=float),
                "Q_t_ai": float(q_t_ai),
                "provider": self.provider_name,
                "model": self.model_name,
                "mode": self.mode_name,
                "prompt_version": getattr(self.config, "prompt_version", "v1"),
                "fallback_used": False,
                "_audit": {
                    "unified_signals": audit_unified,
                    "signal_stability": audit_stability,
                },
            }
        return super().generate_ai_signals(subject_state, round_t)

    def _generate_attribute_salience(
        self, subject_state: Dict[str, object], round_t: int
    ) -> Tuple[np.ndarray, Dict[str, object]]:
        state_jsons = self._format_state_jsons(subject_state)
        prompt = self._render_prompt(
            "attribute_salience_prompt.md",
            {
                "subject_profile": state_jsons["subject_profile"],
                "options_text": _format_options_text(self.scenario_config),
            },
        )

        llm_context = {
            "subject_id": subject_state.get("subject_id", ""),
            "round_t": round_t,
            "signal": "attribute_salience",
        }
        resp = self._call_llm_with_retry(prompt, llm_context=llm_context)
        raw_text = str(resp.get("text", ""))
        try:
            value = self._parse_salience(raw_text)
        except Exception as exc:
            self._emit_runtime_event(
                llm_context=llm_context,
                status="parse_error",
                attempt=int(resp.get("attempt", 1)),
                text=raw_text,
                detail=str(exc),
            )
            raise ValueError(f"LLM salience parse error: {exc}. raw={raw_text[:400]}") from exc
        return value, {
            "prompt_file": "attribute_salience_prompt.md",
            "prompt_text": prompt,
            "raw_text": raw_text,
            "attempt": resp.get("attempt", 1),
            "token_usage": resp.get("token_usage", {}),
        }

    def _generate_option_scores(
        self, subject_state: Dict[str, object], round_t: int
    ) -> Tuple[np.ndarray, Dict[str, object]]:
        state_jsons = self._format_state_jsons(subject_state)
        prompt = self._render_prompt(
            "option_scores_prompt.md",
            {
                "options_text": _format_options_text(self.scenario_config),
                "option_names_json": json.dumps(self.option_names, ensure_ascii=False),
                "subject_profile": state_jsons["subject_profile"],
                "current_W": state_jsons["current_W"],
                "current_U": state_jsons["current_U"],
                "current_P": state_jsons["current_P"],
            },
        )
        llm_context = {
            "subject_id": subject_state.get("subject_id", ""),
            "round_t": round_t,
            "signal": "option_scores",
        }
        resp = self._call_llm_with_retry(prompt, llm_context=llm_context)
        raw_text = str(resp.get("text", ""))
        try:
            value = self._parse_option_scores(raw_text)
        except Exception as exc:
            self._emit_runtime_event(
                llm_context=llm_context,
                status="parse_error",
                attempt=int(resp.get("attempt", 1)),
                text=raw_text,
                detail=str(exc),
            )
            raise ValueError(f"LLM option score parse error: {exc}. raw={raw_text[:400]}") from exc
        return value, {
            "prompt_file": "option_scores_prompt.md",
            "prompt_text": prompt,
            "raw_text": raw_text,
            "attempt": resp.get("attempt", 1),
            "token_usage": resp.get("token_usage", {}),
            "warnings": getattr(self, "_last_option_score_warnings", {}),
        }

    def _generate_confidence(
        self,
        subject_state: Dict[str, object],
        round_t: int,
        a_t_ai: np.ndarray,
        m_t_ai: np.ndarray,
    ) -> Tuple[float, Dict[str, object]]:
        prompt = self._render_prompt(
            "confidence_prompt.md",
            {
                "A_t_ai": json.dumps(a_t_ai.tolist(), ensure_ascii=False),
                "M_t_ai": json.dumps(m_t_ai.tolist(), ensure_ascii=False),
            },
        )
        llm_context = {
            "subject_id": subject_state.get("subject_id", ""),
            "round_t": round_t,
            "signal": "confidence",
        }
        resp = self._call_llm_with_retry(prompt, llm_context=llm_context)
        raw_text = str(resp.get("text", ""))
        try:
            value = self._parse_scalar(raw_text, "confidence")
        except Exception as exc:
            self._emit_runtime_event(
                llm_context=llm_context,
                status="parse_error",
                attempt=int(resp.get("attempt", 1)),
                text=raw_text,
                detail=str(exc),
            )
            raise ValueError(f"LLM confidence parse error: {exc}. raw={raw_text[:400]}") from exc
        return value, {
            "prompt_file": "confidence_prompt.md",
            "prompt_text": prompt,
            "raw_text": raw_text,
            "attempt": resp.get("attempt", 1),
            "token_usage": resp.get("token_usage", {}),
        }


class DeepSeekProvider(LLMProviderBase):
    def __init__(self, config, scenario_config: Dict[str, object]) -> None:
        super().__init__(config, scenario_config)
        if not config.deepseek_api_key:
            raise ValueError("DEEPSEEK_API_KEY is required for deepseek provider.")

        try:
            from openai import OpenAI
        except Exception as exc:
            raise ImportError("openai package is required for DeepSeek provider.") from exc

        self._client = OpenAI(api_key=config.deepseek_api_key, base_url=config.deepseek_base_url)

    @property
    def provider_name(self) -> str:
        return "deepseek"

    @property
    def model_name(self) -> str:
        return self.config.deepseek_model

    def _send_prompt(self, prompt_text: str) -> Dict[str, object]:
        thinking_type = str(getattr(self.config, "deepseek_thinking_type", "disabled")).strip().lower()
        if thinking_type not in {"enabled", "disabled"}:
            thinking_type = "disabled"

        resp = self._client.chat.completions.create(
            model=self.config.deepseek_model,
            messages=[
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": prompt_text},
            ],
            stream=False,
            temperature=self._effective_temperature(),
            extra_body={"thinking": {"type": thinking_type}},
            timeout=float(self.config.llm_timeout_sec),
        )
        text = (resp.choices[0].message.content or "").strip()

        token_usage = {}
        usage = getattr(resp, "usage", None)
        if usage is not None:
            token_usage = {
                "prompt_tokens": getattr(usage, "prompt_tokens", None),
                "completion_tokens": getattr(usage, "completion_tokens", None),
                "total_tokens": getattr(usage, "total_tokens", None),
            }

        return {"text": text, "token_usage": token_usage}


class MiniMaxOpenAIProvider(LLMProviderBase):
    def __init__(self, config, scenario_config: Dict[str, object]) -> None:
        super().__init__(config, scenario_config)

        if not config.minimax_openai_api_key:
            raise ValueError("MINIMAX_OPENAI_API_KEY is required for minimax_openai provider.")

        try:
            from openai import OpenAI
        except Exception as exc:
            raise ImportError("openai package is required for MiniMax OpenAI provider.") from exc

        client_kwargs = {"api_key": config.minimax_openai_api_key}
        if config.minimax_openai_base_url:
            client_kwargs["base_url"] = config.minimax_openai_base_url
        self._client = OpenAI(**client_kwargs)

    @property
    def provider_name(self) -> str:
        return "minimax_openai"

    @property
    def model_name(self) -> str:
        return self.config.minimax_openai_model

    def _send_prompt(self, prompt_text: str) -> Dict[str, object]:
        extra_body = {"reasoning_split": bool(self.config.minimax_reasoning_split)}
        resp = self._client.chat.completions.create(
            model=self.config.minimax_openai_model,
            messages=[
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": prompt_text},
            ],
            extra_body=extra_body,
            temperature=self._effective_temperature(),
            timeout=float(self.config.llm_timeout_sec),
        )
        msg = resp.choices[0].message
        text = (msg.content or "").strip()

        reasoning_text = ""
        details = getattr(msg, "reasoning_details", None)
        if isinstance(details, list) and details:
            first = details[0]
            if isinstance(first, dict):
                reasoning_text = str(first.get("text", ""))

        token_usage = {}
        usage = getattr(resp, "usage", None)
        if usage is not None:
            token_usage = {
                "prompt_tokens": getattr(usage, "prompt_tokens", None),
                "completion_tokens": getattr(usage, "completion_tokens", None),
                "total_tokens": getattr(usage, "total_tokens", None),
            }

        return {"text": text, "reasoning_text": reasoning_text, "token_usage": token_usage}


class MiniMaxAnthropicProvider(LLMProviderBase):
    def __init__(self, config, scenario_config: Dict[str, object]) -> None:
        super().__init__(config, scenario_config)

        if not config.minimax_anthropic_api_key:
            raise ValueError("MINIMAX_ANTHROPIC_API_KEY is required for minimax_anthropic provider.")

        try:
            import anthropic
        except Exception as exc:
            raise ImportError("anthropic package is required for MiniMax Anthropic provider.") from exc

        client_kwargs = {"api_key": config.minimax_anthropic_api_key}
        if config.minimax_anthropic_base_url:
            client_kwargs["base_url"] = config.minimax_anthropic_base_url
        self._client = anthropic.Anthropic(**client_kwargs)

    @property
    def provider_name(self) -> str:
        return "minimax_anthropic"

    @property
    def model_name(self) -> str:
        return self.config.minimax_anthropic_model

    def _send_prompt(self, prompt_text: str) -> Dict[str, object]:
        message = self._client.messages.create(
            model=self.config.minimax_anthropic_model,
            max_tokens=int(self.config.minimax_anthropic_max_tokens),
            system="You are a helpful assistant.",
            messages=[
                {
                    "role": "user",
                    "content": [{"type": "text", "text": prompt_text}],
                }
            ],
            temperature=self._effective_temperature(),
        )

        text_parts: List[str] = []
        thinking_parts: List[str] = []
        for block in getattr(message, "content", []):
            btype = getattr(block, "type", "")
            if btype == "text":
                text_parts.append(str(getattr(block, "text", "")))
            elif btype == "thinking":
                thinking_parts.append(str(getattr(block, "thinking", "")))

        token_usage = {}
        usage = getattr(message, "usage", None)
        if usage is not None:
            token_usage = {
                "input_tokens": getattr(usage, "input_tokens", None),
                "output_tokens": getattr(usage, "output_tokens", None),
            }

        return {
            "text": "\n".join(text_parts).strip(),
            "reasoning_text": "\n".join(thinking_parts).strip(),
            "token_usage": token_usage,
        }


class FallbackProvider(BaseAIProvider):
    def __init__(self, primary: BaseAIProvider, fallback: BaseAIProvider, config, scenario_config: Dict[str, object]) -> None:
        super().__init__(config, scenario_config)
        self.primary = primary
        self.fallback = fallback

    @property
    def provider_name(self) -> str:
        return self.primary.provider_name

    @property
    def model_name(self) -> str:
        return self.primary.model_name

    @property
    def mode_name(self) -> str:
        return self.primary.mode_name

    def _generate_attribute_salience(self, subject_state: Dict[str, object], round_t: int):
        raise NotImplementedError

    def _generate_option_scores(self, subject_state: Dict[str, object], round_t: int):
        raise NotImplementedError

    def _generate_confidence(self, subject_state: Dict[str, object], round_t: int, a_t_ai: np.ndarray, m_t_ai: np.ndarray):
        raise NotImplementedError

    def generate_ai_signals(self, subject_state: Dict[str, object], round_t: int) -> Dict[str, object]:
        try:
            return self.primary.generate_ai_signals(subject_state, round_t)
        except Exception as exc:
            payload = self.fallback.generate_ai_signals(subject_state, round_t)
            payload["fallback_used"] = True
            payload["provider"] = f"{self.primary.provider_name}->rule_based"
            payload["model"] = f"{self.primary.model_name}->rule_engine"
            payload.setdefault("_audit", {})["fallback_reason"] = str(exc)
            return payload


def build_ai_provider(config, scenario_config: Dict[str, object]) -> BaseAIProvider:
    """
    Build provider according to config.ai_mode and config.llm_provider.
    """
    ai_mode = str(getattr(config, "ai_mode", "rule")).strip().lower()
    if ai_mode != "llm":
        return RuleBasedProvider(config, scenario_config)

    provider_name = str(getattr(config, "llm_provider", "deepseek")).strip().lower()
    try:
        if provider_name == "deepseek":
            primary = DeepSeekProvider(config, scenario_config)
        elif provider_name == "minimax_openai":
            primary = MiniMaxOpenAIProvider(config, scenario_config)
        elif provider_name == "minimax_anthropic":
            primary = MiniMaxAnthropicProvider(config, scenario_config)
        else:
            raise ValueError(f"Unsupported llm provider: {provider_name}")
    except Exception:
        if bool(getattr(config, "llm_fallback_to_rule", True)):
            return RuleBasedProvider(config, scenario_config)
        raise

    if bool(getattr(config, "llm_fallback_to_rule", True)):
        fallback = RuleBasedProvider(config, scenario_config)
        return FallbackProvider(primary=primary, fallback=fallback, config=config, scenario_config=scenario_config)

    return primary


# ----------------------------------------
# Backward-compatible function interfaces
# ----------------------------------------

def generate_ai_attribute_salience(
    subject_state: Dict[str, object],
    scenario_config: Dict[str, object],
    round_t: int,
    config,
) -> np.ndarray:
    provider = build_ai_provider(config, scenario_config)
    result = provider.generate_ai_signals(subject_state, round_t)
    return np.asarray(result["A_t_ai"], dtype=float)


def generate_ai_option_scores(
    subject_state: Dict[str, object],
    scenario_config: Dict[str, object],
    round_t: int,
    config,
) -> np.ndarray:
    provider = build_ai_provider(config, scenario_config)
    result = provider.generate_ai_signals(subject_state, round_t)
    return np.asarray(result["M_t_ai"], dtype=float)


def generate_ai_confidence(
    subject_state: Dict[str, object],
    scenario_config: Dict[str, object],
    round_t: int,
    config,
) -> float:
    provider = build_ai_provider(config, scenario_config)
    result = provider.generate_ai_signals(subject_state, round_t)
    return float(result["Q_t_ai"])


def generate_ai_signals(
    subject_state: Dict[str, object],
    scenario_config: Dict[str, object],
    round_t: int,
    config,
) -> Dict[str, object]:
    provider = build_ai_provider(config, scenario_config)
    return provider.generate_ai_signals(subject_state, round_t)
