from __future__ import annotations

from typing import Dict

import numpy as np


LEGACY_MECHANISMS = {
    "human_only": (False, False, False),
    "attention_only": (True, False, False),
    "evaluation_only": (False, True, False),
    "full_ai": (True, True, True),
}


def resolve_mechanisms(params) -> tuple[bool, bool, bool]:
    mode = str(getattr(params, "experiment_mode", "full_ai")).strip().lower()
    defaults = LEGACY_MECHANISMS.get(mode, LEGACY_MECHANISMS["full_ai"])
    overrides = (getattr(params, f"use_ai_{name}", None) for name in ("attention", "evaluation", "uncertainty"))
    return tuple(default if override is None else override for default, override in zip(defaults, overrides))


def update_cognitive_state(w, w0, m, attention, evaluation, confidence, params, *, mechanisms=None):
    """Return the next attention, evaluation, and the weights used for evaluation."""
    use_attention, use_evaluation, _ = resolve_mechanisms(params) if mechanisms is None else mechanisms
    w_next = update_attention(w, w0, attention if use_attention else w, confidence if use_attention else 0.0, params)
    coupling = getattr(params, "coupling_mode", "dynamic")
    if coupling == "dynamic":
        weights = w_next
    elif coupling == "initial":
        weights = w0
    elif coupling == "uniform":
        weights = np.full_like(w0, 1.0 / len(w0))
    else:
        raise ValueError(f"Unknown evaluation coupling: {coupling}")
    m_next = update_evaluation(m, evaluation, weights, params) if use_evaluation else np.clip(m, 0.0, 1.0)
    return w_next, m_next, weights


def update_attention(
    W_t: np.ndarray,
    W0: np.ndarray,
    A_t_ai: np.ndarray,
    Q_t_ai: float,
    params,
) -> np.ndarray:
    """
    功能说明:
    更新 attention 权重 W_t_h。

    输入参数说明:
    - W_t: 当前注意力。
    - W0: baseline 注意力。
    - A_t_ai: AI 属性强调向量。
    - Q_t_ai: AI 单一置信度（论文中的 Q_t^{AI}）。
    - params: 配置对象，需包含 gamma_h/lambda_h/min_attention。

    输出说明:
    - np.ndarray，非负且和为1。

    核心逻辑说明:
    - 原理论: baseline 回归 + AI 拉动。
    - 工程实现: W_t + gamma*(W0-W_t) + lambda*Q*(A-W_t)。
    - 最终做截断和归一化，保证概率解释成立。
    """
    w_t = np.asarray(W_t, dtype=float)
    w0 = np.asarray(W0, dtype=float)
    a_t_ai = np.asarray(A_t_ai, dtype=float)

    drift_to_baseline = params.gamma_h * (w0 - w_t)
    ai_pull = params.lambda_h * float(Q_t_ai) * (a_t_ai - w_t)

    w_next = w_t + drift_to_baseline + ai_pull
    w_next = np.clip(w_next, params.min_attention, None)
    w_next = w_next / float(w_next.sum())
    return w_next


def update_evaluation(
    M_t: np.ndarray,
    M_t_ai: np.ndarray,
    W_t1: np.ndarray,
    params,
) -> np.ndarray:
    """
    功能说明:
    更新人的评价矩阵 M_t_h。

    输入参数说明:
    - M_t: 当前人类评价矩阵。
    - M_t_ai: AI 参考评分矩阵。
    - W_t1: 更新后的注意力。
    - params: 配置对象，需包含 beta_0。

    输出说明:
    - np.ndarray，值域 [0,1]。

    核心逻辑说明:
    - 原理论: AI评分是 reference signal，不是真值。
    - 工程实现: 按属性注意力调制更新强度 beta_effective = beta_0 * W_t1[k]。
    - 属性越重要，AI评分越容易影响该列评价。
    """
    m_t = np.asarray(M_t, dtype=float)
    m_ai = np.asarray(M_t_ai, dtype=float)
    w_t1 = np.asarray(W_t1, dtype=float)

    m_next = m_t.copy()
    for k in range(m_t.shape[1]):
        beta_effective = float(params.beta_0 * w_t1[k])
        m_next[:, k] = (1.0 - beta_effective) * m_t[:, k] + beta_effective * m_ai[:, k]

    return np.clip(m_next, 0.0, 1.0)


def compute_local_uncertainty(
    M_t1: np.ndarray,
    M_t_ai: np.ndarray,
    Q_t_ai: float,
    history: Dict[str, object],
    params,
    *,
    diagnostics=None,
) -> np.ndarray:
    """
    功能说明:
    更新局部不确定性矩阵 U_t_h。

    输入参数说明:
    - M_t1: 当前轮更新后人类评价矩阵。
    - M_t_ai: 当前轮AI参考评价矩阵。
    - Q_t_ai: AI单一置信度。
    - history: 历史记录（包含M_history）。
    - params: 配置对象，需包含不确定性权重参数。

    输出说明:
    - np.ndarray，shape 与 M_t1 相同，值域 [0,1]。

    核心逻辑说明:
    - legacy: 保留原工程逻辑，含弱 Q_t_ai 项。
    - paper_aligned: 由评价分歧、历史波动、评价模糊度构成，不让 Q_t_ai 扩张为全局门控。
    """
    m_t1 = np.asarray(M_t1, dtype=float)
    m_ai = np.asarray(M_t_ai, dtype=float)

    mode = str(getattr(params, "uncertainty_mode", "legacy")).strip().lower()
    m_history = history.get("M_history", []) if history else []

    if mode == "paper_aligned":
        disagreement_term = np.abs(m_t1 - m_ai)
        if len(m_history) >= 1:
            m_prev = np.asarray(m_history[-1], dtype=float)
            history_volatility = np.abs(m_t1 - m_prev)
        else:
            history_volatility = np.zeros_like(disagreement_term)
        ambiguity_term = 1.0 - 2.0 * np.abs(m_t1 - 0.5)
        ambiguity_term = np.clip(ambiguity_term, 0.0, 1.0)

        weights = np.asarray(
            [
                float(getattr(params, "uncertainty_disagreement_weight", 0.45)),
                float(getattr(params, "uncertainty_history_weight", 0.15)),
                float(getattr(params, "uncertainty_ambiguity_weight", 0.25)),
            ],
            dtype=float,
        )
        weights = np.clip(weights, 0.0, None)
        if float(weights.sum()) <= 1e-12:
            weights = np.asarray([0.45, 0.15, 0.25], dtype=float)
        weights = weights / float(weights.sum())
        if diagnostics is not None:
            diagnostics.update(disagreement=weights[0] * disagreement_term,
                               history=weights[1] * history_volatility, ambiguity=weights[2] * ambiguity_term)

        u_next = (
            weights[0] * disagreement_term
            + weights[1] * history_volatility
            + weights[2] * ambiguity_term
        )
        return np.clip(u_next, 0.0, 1.0)

    diff_term = np.abs(m_t1 - m_ai)
    conf_term = (1.0 - float(Q_t_ai)) * np.ones_like(diff_term)

    if len(m_history) >= 2:
        m_prev = np.asarray(m_history[-1], dtype=float)
        history_volatility = np.abs(m_t1 - m_prev)
    else:
        history_volatility = np.zeros_like(diff_term)
    if diagnostics is not None:
        diagnostics.update(disagreement=params.uncertainty_diff_weight * diff_term,
                           confidence=params.uncertainty_conf_weight * conf_term,
                           history=params.uncertainty_history_weight * history_volatility)

    u_next = (
        params.uncertainty_diff_weight * diff_term
        + params.uncertainty_conf_weight * conf_term
        + params.uncertainty_history_weight * history_volatility
    )
    return np.clip(u_next, 0.0, 1.0)


def _compute_perceived_distance_matrix(M_t: np.ndarray, U_t: np.ndarray, params) -> np.ndarray:
    """
    Perceived distance proxy shared by feedback variants.
    theta_h controls how strongly local uncertainty reshapes distance.
    """
    m = np.asarray(M_t, dtype=float)
    u = np.asarray(U_t, dtype=float)
    n_opt = m.shape[0]
    distances = np.zeros((n_opt, n_opt), dtype=float)

    for i in range(n_opt):
        for j in range(n_opt):
            if i == j:
                continue
            local_scale = 1.0 + float(params.theta_h) * (u[i] + u[j])
            local_scale = np.clip(local_scale, 1e-8, None)
            distances[i, j] = float(np.sqrt(np.sum(((m[i] - m[j]) ** 2) / local_scale)))
    return distances


def build_comparison_matrix(num_options: int) -> np.ndarray:
    """
    功能说明:
    构建 DFT 风格 comparison matrix C。

    输入参数说明:
    - num_options: 方案数量。

    输出说明:
    - np.ndarray，shape=[num_options, num_options]。

    核心逻辑说明:
    - 对角为1，非对角为 -1/(n-1)，使得行和为0。
    - 该结构用于构造“相对效价”而非绝对效价。
    """
    if num_options < 2:
        return np.ones((1, 1), dtype=float)

    off_diag = -1.0 / float(num_options - 1)
    c = np.full((num_options, num_options), off_diag, dtype=float)
    np.fill_diagonal(c, 1.0)
    return c


def build_feedback_matrix_engineering(M_t1: np.ndarray, U_t1: np.ndarray, params) -> np.ndarray:
    """
    功能说明:
    构建反馈矩阵 S_t_h。

    输入参数说明:
    - M_t1: 当前人类评价矩阵。
    - U_t1: 当前局部不确定性矩阵。
    - params: 配置对象，需包含 phi_h/theta_h。

    输出说明:
    - np.ndarray，shape=[num_options, num_options]。

    核心逻辑说明:
    - 先由评价矩阵与局部不确定性构造“感知距离”。
    - 再由感知距离构造“竞争抑制”强度：方案越接近，抑制越强。
    - 对角元表示自延续，非对角元为负值，表示竞争抑制。
    - 该实现遵循论文的“距离->竞争”语义，不采用 similarity-normalized 结构。
    """
    m = np.asarray(M_t1, dtype=float)
    n_opt = m.shape[0]

    if n_opt <= 1:
        return np.ones((n_opt, n_opt), dtype=float)

    distance_matrix = _compute_perceived_distance_matrix(M_t1, U_t1, params)
    competition = np.zeros((n_opt, n_opt), dtype=float)

    for i in range(n_opt):
        for j in range(n_opt):
            if i == j:
                continue
            competition[i, j] = 1.0 / (1.0 + distance_matrix[i, j])

    s = np.zeros((n_opt, n_opt), dtype=float)
    for i in range(n_opt):
        comp_row = competition[i].copy()
        comp_row[i] = 0.0
        row_sum = float(comp_row.sum())
        if row_sum <= 1e-12:
            comp_norm = np.zeros(n_opt, dtype=float)
            comp_norm[np.arange(n_opt) != i] = 1.0 / float(n_opt - 1)
        else:
            comp_norm = comp_row / row_sum

        s[i, i] = params.phi_h
        for j in range(n_opt):
            if i != j:
                s[i, j] = -(1.0 - params.phi_h) * comp_norm[j]

    return s


def build_feedback_matrix_paper(M_t: np.ndarray, U_t: np.ndarray, params) -> np.ndarray:
    """
    论文同构反馈矩阵:
    s_ii = alpha_h
    s_ij = -phi_h * exp(-delta_h * D_ij^2)
    """
    m = np.asarray(M_t, dtype=float)
    n_opt = m.shape[0]
    if n_opt <= 1:
        return np.ones((n_opt, n_opt), dtype=float)

    distance_matrix = _compute_perceived_distance_matrix(M_t, U_t, params)
    s = np.zeros((n_opt, n_opt), dtype=float)
    alpha = float(getattr(params, "alpha_h", getattr(params, "phi_h", 0.80)))
    phi = float(getattr(params, "phi_h", 0.80))
    delta = float(getattr(params, "delta_h", 3.0))

    for i in range(n_opt):
        s[i, i] = alpha
        for j in range(n_opt):
            if i != j:
                s[i, j] = -phi * np.exp(-delta * distance_matrix[i, j] ** 2)
    return s


def build_feedback_matrix(M_t1: np.ndarray, U_t1: np.ndarray, params) -> np.ndarray:
    """Dispatch feedback matrix construction by params.feedback_mode."""
    mode = str(getattr(params, "feedback_mode", "engineering")).strip().lower()
    if mode == "paper":
        return build_feedback_matrix_paper(M_t1, U_t1, params)
    return build_feedback_matrix_engineering(M_t1, U_t1, params)


def compute_process_noise(U_t1: np.ndarray, params, rng: np.random.Generator) -> np.ndarray:
    """
    功能说明:
    计算异方差过程噪声 epsilon_t。

    输入参数说明:
    - U_t1: 当前局部不确定性矩阵。
    - params: 配置对象，需包含 noise_scale。
    - rng: numpy随机生成器。

    输出说明:
    - np.ndarray，长度=方案数。

    核心逻辑说明:
    - 每个方案噪声方差独立。
    - 不确定性越高，噪声越大（heteroscedastic）。
    - 不复用其他理论参数（如 eta_h）以保持参数语义清晰。
    """
    sigma = process_noise_scale(U_t1, params)
    return rng.normal(loc=0.0, scale=sigma, size=len(sigma))


def process_noise_scale(uncertainty: np.ndarray, params) -> np.ndarray:
    return params.noise_scale * (1.0 + np.asarray(uncertainty, dtype=float).mean(axis=1))


def compute_valence(
    C: np.ndarray,
    M_t1: np.ndarray,
    W_t1: np.ndarray,
    epsilon_t: np.ndarray,
) -> np.ndarray:
    """
    功能说明:
    计算效价向量 V_t_h。

    输入参数说明:
    - C: comparison matrix。
    - M_t1: 当前评价矩阵。
    - W_t1: 当前注意力向量。
    - epsilon_t: 过程噪声向量。

    输出说明:
    - np.ndarray，长度=方案数。

    核心逻辑说明:
    - 严格按论文主式实现：V_t = C @ (M_t1 @ W_t1) + epsilon_t。
    - 仅保留必要数值类型转换，不改变主公式结构。
    """
    utility = np.asarray(M_t1, dtype=float) @ np.asarray(W_t1, dtype=float)
    return np.asarray(C, dtype=float) @ utility + np.asarray(epsilon_t, dtype=float)


def update_preference(P_t: np.ndarray, S_t: np.ndarray, V_t: np.ndarray) -> np.ndarray:
    """
    功能说明:
    更新偏好状态 P_t_h。

    输入参数说明:
    - P_t: 当前偏好向量。
    - S_t: 反馈矩阵。
    - V_t: 当前效价向量。

    输出说明:
    - np.ndarray，长度=方案数。

    核心逻辑说明:
    - 按扩展DFT形式更新: P_t1 = S_t @ P_t + V_t。
    """
    return np.asarray(S_t, dtype=float) @ np.asarray(P_t, dtype=float) + np.asarray(V_t, dtype=float)


def check_stopping_rule(
    P_t1: np.ndarray,
    threshold: float,
    round_t: int,
    max_rounds: int,
) -> tuple[bool, str, int, float]:
    """
    功能说明:
    检查是否触发停止规则。

    输入参数说明:
    - P_t1: 当前偏好向量。
    - threshold: 决策阈值。
    - round_t: 当前轮次。
    - max_rounds: 最大轮数。

    输出说明:
    - (decision_flag, reason, winner_index, max_preference)

    核心逻辑说明:
    - 任一方案偏好达到阈值 -> threshold_reached。
    - 否则达到最大轮次 -> max_rounds_reached。
    - 否则继续迭代。
    """
    p = np.asarray(P_t1, dtype=float)
    winner_index = int(np.argmax(p))
    max_pref = float(p[winner_index])

    if max_pref >= float(threshold):
        return True, "threshold_reached", winner_index, max_pref

    if round_t >= max_rounds:
        return True, "max_rounds_reached", winner_index, max_pref

    return False, "continue", winner_index, max_pref
