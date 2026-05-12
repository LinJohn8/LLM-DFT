from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd

from .config import ATTRIBUTE_MAPPING, ATTRIBUTE_NAMES, get_scenario_matrix


def _safe_mean(values: list[float]) -> float:
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        return 0.5
    if np.all(np.isnan(arr)):
        return 0.5
    return float(np.nanmean(arr))


_THEORY_WEIGHTED_MAPPING: Dict[str, Dict[str, float]] = {
    "health": {
        "FRUITS_VEGGIES": 0.20,
        "BMI_RANGE": 0.15,
        "DAILY_STEPS": 0.25,
        "SLEEP_HOURS": 0.25,
        "WEEKLY_MEDITATION": 0.15,
    },
    "social": {
        "CORE_CIRCLE": 0.30,
        "SUPPORTING_OTHERS": 0.20,
        "SOCIAL_NETWORK": 0.20,
        "DONATION": 0.10,
        "PLACES_VISITED": 0.20,
    },
    "achievement": {
        "ACHIEVEMENT": 0.35,
        "FLOW": 0.25,
        "TODO_COMPLETED": 0.20,
        "PERSONAL_AWARDS": 0.10,
        "LIVE_VISION": 0.10,
    },
    "emotion": {
        "DAILY_STRESS": 0.35,
        "DAILY_SHOUTING": 0.20,
        "LOST_VACATION": 0.15,
        "TIME_FOR_PASSION": 0.30,
    },
}


def _weighted_mean_from_row(row: pd.Series, weights: Dict[str, float]) -> float:
    items = []
    for col, weight in weights.items():
        val = float(row.get(col, np.nan))
        if not np.isnan(val):
            items.append((val, float(weight)))
    if not items:
        return 0.5
    denom = float(sum(w for _, w in items))
    if denom <= 1e-12:
        return 0.5
    return float(sum(v * w for v, w in items) / denom)


def map_row_to_attribute_profile(row: pd.Series, config=None) -> np.ndarray:
    """
    功能说明:
    将单个被试的问卷行映射为 5 维属性层向量。

    输入参数说明:
    - row: 单个样本行（建议为 preprocess_data 后的行）。

    输出说明:
    - np.ndarray，长度为5，顺序与 ATTRIBUTE_NAMES 一致，元素范围 [0,1]。

    核心逻辑说明:
    - 按约定字段聚合到 health/social/achievement/emotion/resource。
    - mapping_profile_version 只改变属性画像 operationalization，不改变 DFT 主机制。
    - emotion 中负向题目已在预处理阶段完成反向，因此可以直接平均。
    - resource 保持资源条件纯粹性，仅使用收入+年龄弱信号。
    """
    version = str(getattr(config, "mapping_profile_version", "equal_weight")).strip().lower()
    result: Dict[str, float] = {}

    for attr in ["health", "social", "achievement", "emotion"]:
        if version in {"theory_weighted", "resource_light"}:
            result[attr] = np.clip(_weighted_mean_from_row(row, _THEORY_WEIGHTED_MAPPING[attr]), 0.0, 1.0)
        else:
            cols = ATTRIBUTE_MAPPING[attr]
            values = [float(row.get(col, np.nan)) for col in cols]
            result[attr] = np.clip(_safe_mean(values), 0.0, 1.0)

    income = float(row.get("SUFFICIENT_INCOME", np.nan))
    age_resource = float(row.get("AGE_RESOURCE", np.nan))

    # resource 不进入 WORK_LIFE_BALANCE_SCORE，避免把结果性指标混入资源属性。
    # AGE 仅作为弱资源线索，故采用较低权重。
    weighted_items = []
    if not np.isnan(income):
        weighted_items.append((income, 0.85))
    if not np.isnan(age_resource):
        weighted_items.append((age_resource, 0.15))

    if not weighted_items:
        resource_score = 0.5
    else:
        weight_sum = float(sum(w for _, w in weighted_items))
        weighted_sum = float(sum(v * w for v, w in weighted_items))
        resource_score = weighted_sum / max(weight_sum, 1e-12)

    resource_score = float(np.clip(resource_score, 0.0, 1.0))
    if version == "resource_light":
        # Resource-light robustness version: shrink resource toward neutral so
        # downstream effects are not dominated by resource profile strength.
        resource_score = 0.5 + 0.55 * (resource_score - 0.5)

    result["resource"] = np.clip(resource_score, 0.0, 1.0)

    profile = np.asarray([result[a] for a in ATTRIBUTE_NAMES], dtype=float)
    return np.clip(profile, 0.0, 1.0)


def build_initial_attention(attribute_profile: np.ndarray) -> np.ndarray:
    """
    功能说明:
    初始化人的 baseline attention 向量 W0_h。

    输入参数说明:
    - attribute_profile: 5维属性画像。

    输出说明:
    - np.ndarray，非负且和为1。

    核心逻辑说明:
    - 工程化近似: 用“个人属性得分 + 微小平滑项”构造初始注意力。
    - 该步骤属于工程初始化，用于给动态系统提供初始状态，不改变论文核心动态机制。
    """
    base = np.asarray(attribute_profile, dtype=float)
    base = np.clip(base, 0.0, 1.0) + 0.05
    denom = float(base.sum())
    if denom <= 0:
        return np.ones_like(base) / len(base)
    return base / denom


def build_initial_evaluation(attribute_profile: np.ndarray, scenario_config: Dict[str, object]) -> np.ndarray:
    """
    功能说明:
    构造人的初始评价矩阵 M_t_h（方案 x 属性）。

    输入参数说明:
    - attribute_profile: 5维属性画像。
    - scenario_config: 方案配置。

    输出说明:
    - np.ndarray，shape=[num_options, num_attributes]，值域 [0,1]。

    核心逻辑说明:
    - 用方案模板 + 个人属性画像融合。
    - AI 评分不是真值，因此人的初值保留主导地位。
    - 该步骤属于工程初始化，不属于论文核心动态机制本体。
    """
    _, _, scenario_matrix = get_scenario_matrix(scenario_config)
    profile_row = attribute_profile.reshape(1, -1)
    m0 = 0.60 * scenario_matrix + 0.40 * profile_row
    return np.clip(m0, 0.0, 1.0)


def build_initial_preference(attribute_profile: np.ndarray, scenario_config: Dict[str, object]) -> np.ndarray:
    """
    功能说明:
    构建初始偏好状态 P_t_h。

    输入参数说明:
    - attribute_profile: 5维属性画像。
    - scenario_config: 方案配置。

    输出说明:
    - np.ndarray，长度为方案数。

    核心逻辑说明:
    - 先依据 baseline attention 估计各方案效用，再零均值化。
    - 零均值有助于后续 DFT 演化更稳定。
    - 该步骤属于工程初始化，不属于论文核心动态机制本体。
    """
    w0 = build_initial_attention(attribute_profile)
    _, _, scenario_matrix = get_scenario_matrix(scenario_config)
    utilities = scenario_matrix @ w0
    return utilities - float(np.mean(utilities))


def build_initial_uncertainty(attribute_profile: np.ndarray, scenario_config: Dict[str, object]) -> np.ndarray:
    """
    功能说明:
    构建局部不确定性矩阵 U_t_h（方案 x 属性）。

    输入参数说明:
    - attribute_profile: 5维属性画像。
    - scenario_config: 方案配置。

    输出说明:
    - np.ndarray，shape=[num_options, num_attributes]，值域 [0,1]。

    核心逻辑说明:
    - 属性接近中性(0.5)时个体自信度较低，不确定性更高。
    - 方案模板与个体画像偏差越大，不确定性也更高。
    - 该步骤属于工程初始化，不属于论文核心动态机制本体。
    """
    _, _, scenario_matrix = get_scenario_matrix(scenario_config)
    attr_uncertainty = 1.0 - 2.0 * np.abs(np.asarray(attribute_profile, dtype=float) - 0.5)
    attr_uncertainty = np.clip(attr_uncertainty, 0.0, 1.0)

    option_gap = np.abs(scenario_matrix - attribute_profile.reshape(1, -1))
    u0 = 0.50 * attr_uncertainty.reshape(1, -1) + 0.50 * option_gap
    return np.clip(u0, 0.0, 1.0)
