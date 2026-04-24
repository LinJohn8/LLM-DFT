from __future__ import annotations

from pathlib import Path
from typing import Iterable, List

import numpy as np
import pandas as pd

from .config import NEGATIVE_COLUMNS


AGE_TO_RESOURCE = {
    "less than 20": 0.20,
    "21 to 35": 0.45,
    "36 to 50": 0.70,
    "51 or more": 0.90,
}


def load_data(csv_path: str | Path) -> pd.DataFrame:
    """
    功能说明:
    读取原始CSV问卷数据，并做基础路径与空表检查。

    输入参数说明:
    - csv_path: str | Path，CSV 文件路径。

    输出说明:
    - 返回 pandas.DataFrame。

    核心逻辑说明:
    - 检查路径是否存在。
    - 使用 pandas 读取。
    - 如果文件为空则抛出异常，避免后续静默失败。
    """
    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV file not found: {csv_path}")

    df = pd.read_csv(csv_path)
    if df.empty:
        raise ValueError(f"CSV is empty: {csv_path}")
    return df


def normalize_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    功能说明:
    对 DataFrame 中可数值化特征统一进行 Min-Max 归一化到 [0,1]。

    输入参数说明:
    - df: 预处理中的DataFrame。

    输出说明:
    - 返回归一化后的 DataFrame（拷贝）。

    核心逻辑说明:
    - 对数值列执行 min-max。
    - 常数列置为0.5，避免除零并保持中性。
    - 保持非数值列原样。
    """
    out = df.copy()
    numeric_cols = [
        col
        for col in out.columns
        if pd.api.types.is_numeric_dtype(out[col]) and col not in {"subject_id"}
    ]

    for col in numeric_cols:
        series = out[col].astype(float)
        col_min = series.min(skipna=True)
        col_max = series.max(skipna=True)

        if pd.isna(col_min) or pd.isna(col_max):
            out[col] = 0.5
            continue

        if np.isclose(col_max, col_min):
            out[col] = 0.5
        else:
            out[col] = (series - col_min) / (col_max - col_min)

        out[col] = out[col].clip(0.0, 1.0)

    return out


def reverse_negative_features(df: pd.DataFrame, negative_cols: Iterable[str]) -> pd.DataFrame:
    """
    功能说明:
    将负向指标做反向处理，使得值越大代表状态越好。

    输入参数说明:
    - df: 已归一化DataFrame。
    - negative_cols: 需要反向处理的字段集合。

    输出说明:
    - 返回处理后的 DataFrame（拷贝）。

    核心逻辑说明:
    - 对每个负向字段执行 1 - x。
    - 如果列缺失则跳过（工程上容忍轻微 schema 变化）。
    """
    out = df.copy()
    for col in negative_cols:
        if col in out.columns:
            out[col] = 1.0 - out[col].astype(float)
            out[col] = out[col].clip(0.0, 1.0)
    return out


def preprocess_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    功能说明:
    完成字段清洗、类型转换、归一化、负向反向处理、ID构建。

    输入参数说明:
    - df: 原始数据 DataFrame。

    输出说明:
    - 返回可直接进入映射与仿真的 DataFrame。

    核心逻辑说明:
    - 标准化列名格式。
    - 将 AGE 文本映射为弱资源特征 AGE_RESOURCE。
    - WORK_LIFE_BALANCE_SCORE 保留为外部结果变量（可用于描述统计/验证），
      但不进入 resource 属性映射。
    - 数值列转 float 并用中位数填补缺失。
    - 归一化 -> 负向反向。
    - 生成 subject_id 便于日志追踪。
    """
    out = df.copy()
    out.columns = [str(c).strip() for c in out.columns]

    if "subject_id" not in out.columns:
        out.insert(0, "subject_id", np.arange(1, len(out) + 1, dtype=int))

    if "AGE" in out.columns:
        age_series = out["AGE"].astype(str).str.strip().str.lower()
        out["AGE_RESOURCE"] = age_series.map(AGE_TO_RESOURCE).fillna(0.50)
    else:
        out["AGE_RESOURCE"] = 0.50

    # 尝试将除时间/类别字段外的列转为数值
    non_numeric_guard: List[str] = ["Timestamp", "AGE", "GENDER"]
    candidate_numeric_cols = [c for c in out.columns if c not in non_numeric_guard]

    for col in candidate_numeric_cols:
        out[col] = pd.to_numeric(out[col], errors="coerce")

    # 中位数填补，保证后续矩阵运算稳定
    for col in candidate_numeric_cols:
        if col == "subject_id":
            continue
        median_val = out[col].median(skipna=True)
        if pd.isna(median_val):
            median_val = 0.0
        out[col] = out[col].fillna(median_val)

    out = normalize_features(out)
    out = reverse_negative_features(out, NEGATIVE_COLUMNS)
    return out
