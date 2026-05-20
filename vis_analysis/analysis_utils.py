from __future__ import annotations

from pathlib import Path
import re
from typing import Iterable

import numpy as np
import pandas as pd

TARGET_FEEDBACK_MODE = "engineering"
TARGET_UNCERTAINTY_MODE = "paper_aligned"

METRIC_COLUMNS = [
    "attention_shift",
    "evaluation_revision",
    "preference_margin",
    "decision_round",
    "final_alignment_to_ai",
]

CONFIDENCE_COLUMNS = [
    "confidence_mean",
    "confidence_std",
    "confidence_final",
    "confidence_min",
    "confidence_max",
    "confidence_range",
    "confidence_rounds",
]

BASE_COLUMNS = [
    "scenario_name",
    "scenario_group",
    "experiment_mode",
    "prior_group",
    "subject_id",
    "feedback_mode",
    "uncertainty_mode",
    "source_folder",
]

EXPERIMENT_MODE_ORDER = ["human_only", "attention_only", "evaluation_only", "full_ai"]
SCENARIO_ORDER = ["low_conflict", "high_conflict"]
PRIOR_ORDER = ["weak_prior", "strong_prior", "unknown"]


def normalize_experiment_mode(value: object) -> str | None:
    if value is None:
        return None
    key = str(value).strip().lower()
    if key in {"human_only", "attention_only", "evaluation_only", "full_ai"}:
        return key
    return None


def normalize_scenario_group(value: object) -> str | None:
    if value is None:
        return None
    key = str(value).strip().lower()
    if key in {"low_conflict", "high_conflict"}:
        return key
    if key in {"wellbeing_default", "default", "low"}:
        return "low_conflict"
    if key in {"wellbeing_high_conflict", "high"}:
        return "high_conflict"
    return None


def infer_scenario_group_from_name(scenario_name: object) -> str | None:
    if scenario_name is None:
        return None
    key = str(scenario_name).strip().lower()
    if key == "wellbeing_high_conflict":
        return "high_conflict"
    if key == "wellbeing_default":
        return "low_conflict"
    return normalize_scenario_group(key)


def infer_scenario_group_from_folder(folder: object) -> str | None:
    if folder is None:
        return None
    text = str(folder).strip().lower().replace("\\", "/")
    if "high_conflict" in text or "high-conflict" in text:
        return "high_conflict"
    if "low_conflict" in text or "low-conflict" in text:
        return "low_conflict"

    # Fallback for simplified folder tags like "...-high-..." / "...-low-..."
    if re.search(r"(^|[/_.-])high([/_.-]|$)", text):
        return "high_conflict"
    if re.search(r"(^|[/_.-])low([/_.-]|$)", text):
        return "low_conflict"
    return None


def ensure_columns(df: pd.DataFrame, columns: Iterable[str]) -> pd.DataFrame:
    out = df.copy()
    for col in columns:
        if col not in out.columns:
            out[col] = np.nan
    return out


def safe_read_csv(path: Path) -> pd.DataFrame:
    try:
        return pd.read_csv(path)
    except Exception:
        return pd.DataFrame()


def build_next_analysis_run_dir(base_dir: Path) -> Path:
    base_dir.mkdir(parents=True, exist_ok=True)
    max_idx = 0
    pattern = re.compile(r"^analysis_run_(\d{3})$")
    for child in base_dir.iterdir():
        if not child.is_dir():
            continue
        match = pattern.match(child.name)
        if match:
            max_idx = max(max_idx, int(match.group(1)))
    run_dir = base_dir / f"analysis_run_{max_idx + 1:03d}"
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir


def _summary_for_metric(df: pd.DataFrame, metric: str) -> pd.DataFrame:
    grouped = (
        df.groupby(["scenario_group", "experiment_mode", "prior_group"], dropna=False)[metric]
        .agg(["mean", "std", "median", "count"])
        .reset_index()
    )
    rename_map = {
        "mean": f"{metric}_mean",
        "std": f"{metric}_std",
        "median": f"{metric}_median",
        "count": f"{metric}_count",
    }
    return grouped.rename(columns=rename_map)


def _sort_key(series: pd.Series) -> pd.Series:
    return series.map(
        {
            "low_conflict": 0,
            "high_conflict": 1,
            "human_only": 0,
            "attention_only": 1,
            "evaluation_only": 2,
            "full_ai": 3,
            "weak_prior": 0,
            "strong_prior": 1,
            "unknown": 2,
        }
    ).fillna(99)


def build_grouped_summary(subject_df: pd.DataFrame, metrics: list[str]) -> pd.DataFrame:
    key_cols = ["scenario_group", "experiment_mode", "prior_group"]
    summary = subject_df[key_cols].drop_duplicates().copy()
    for metric in metrics:
        part = _summary_for_metric(subject_df, metric)
        summary = summary.merge(part, on=key_cols, how="left")
    summary = summary.sort_values(
        by=["scenario_group", "experiment_mode", "prior_group"],
        key=_sort_key,
    )
    return summary.reset_index(drop=True)


def build_main_results_summary(subject_df: pd.DataFrame) -> pd.DataFrame:
    return build_grouped_summary(subject_df, METRIC_COLUMNS)


def build_confidence_summary(subject_df: pd.DataFrame) -> pd.DataFrame:
    return build_grouped_summary(subject_df, CONFIDENCE_COLUMNS)
