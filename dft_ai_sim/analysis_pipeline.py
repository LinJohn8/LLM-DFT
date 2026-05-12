from __future__ import annotations

from pathlib import Path
from typing import Dict

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .io_utils import _ensure_dir, generate_mechanism_summary_tables


def _safe_read(path: Path) -> pd.DataFrame:
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except Exception:
        return pd.DataFrame()


def _write_table(df: pd.DataFrame, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8-sig")
    return path


def _numeric_summary(df: pd.DataFrame, group_cols: list[str], metric_cols: list[str]) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(columns=group_cols + ["num_subjects"] + [f"mean_{c}" for c in metric_cols])
    valid_metrics = [c for c in metric_cols if c in df.columns]
    valid_groups = [c for c in group_cols if c in df.columns]
    if not valid_groups:
        valid_groups = ["_all"]
        df = df.copy()
        df["_all"] = "all"
    out = df.groupby(valid_groups, dropna=False).agg(
        num_subjects=("subject_id", "nunique"),
        **{f"mean_{c}": (c, "mean") for c in valid_metrics},
    )
    return out.reset_index()


def _plot_bar(df: pd.DataFrame, x_col: str, y_col: str, title: str, path: Path) -> None:
    if df.empty or x_col not in df.columns or y_col not in df.columns:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 4), constrained_layout=True)
    ax.bar(df[x_col].astype(str), pd.to_numeric(df[y_col], errors="coerce"), color="#4C78A8")
    ax.set_title(title)
    ax.set_xlabel(x_col)
    ax.set_ylabel(y_col)
    ax.tick_params(axis="x", rotation=15)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_parameter_heatmaps(sensitivity_summary_path: str | Path, output_dir: str | Path | None = None) -> Dict[str, Path]:
    """
    Generate parameter heatmaps from sensitivity_summary.csv.

    The runner records one row per scan case. Heatmaps are generated when the
    corresponding two-dimensional scan columns are present.
    """
    summary_path = Path(sensitivity_summary_path)
    df = _safe_read(summary_path)
    out_dir = _ensure_dir(Path(output_dir) if output_dir else summary_path.parent / "figures")
    paths: Dict[str, Path] = {}
    if df.empty:
        return paths

    heatmap_specs = [
        ("gamma_h", "lambda_h", "mean_attention_shift", "gamma_lambda_attention_shift.png"),
        ("gamma_h", "lambda_h", "mean_AAC", "gamma_lambda_AAC.png"),
        ("beta_0", "decision_threshold", "mean_evaluation_revision", "beta_threshold_eval_revision.png"),
        ("beta_0", "decision_threshold", "mean_EAC", "beta_threshold_EAC.png"),
    ]

    for x_col, y_col, val_col, filename in heatmap_specs:
        if not {x_col, y_col, val_col}.issubset(df.columns):
            continue
        pivot = df.pivot_table(index=y_col, columns=x_col, values=val_col, aggfunc="mean")
        if pivot.empty:
            continue
        fig, ax = plt.subplots(figsize=(6.5, 4.8), constrained_layout=True)
        im = ax.imshow(pivot.to_numpy(dtype=float), aspect="auto", cmap="viridis")
        ax.set_xticks(np.arange(len(pivot.columns)))
        ax.set_xticklabels([str(v) for v in pivot.columns])
        ax.set_yticks(np.arange(len(pivot.index)))
        ax.set_yticklabels([str(v) for v in pivot.index])
        ax.set_xlabel(x_col)
        ax.set_ylabel(y_col)
        ax.set_title(val_col)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        path = out_dir / filename
        fig.savefig(path, dpi=180)
        plt.close(fig)
        paths[filename] = path
    return paths


def run_full_analysis_pipeline(output_folder: str | Path) -> Dict[str, Path]:
    """
    Load one output folder and generate ISR/OS-style publication tables.

    This is an analysis layer only; it reads saved simulation outputs and does
    not rerun or modify the DFT dynamics.
    """
    root = Path(output_folder)
    analysis_dir = _ensure_dir(root / "analysis")
    final_tables_dir = _ensure_dir(analysis_dir / "final_paper_tables")
    figures_dir = _ensure_dir(analysis_dir / "figure_summary")

    generate_mechanism_summary_tables(root)

    final_df = _safe_read(root / "final_results" / "final_results.csv")
    mechanism_df = _safe_read(analysis_dir / "mechanism_metrics.csv")
    autonomy_df = _safe_read(analysis_dir / "autonomy_metrics.csv")
    path_df = _safe_read(analysis_dir / "path_dependence_metrics.csv")

    if not autonomy_df.empty:
        autonomy_subject = autonomy_df.groupby("subject_id", as_index=False)[["AAC", "EAC", "HSR"]].mean()
    else:
        autonomy_subject = pd.DataFrame(columns=["subject_id", "AAC", "EAC", "HSR"])

    merged = mechanism_df.copy()
    if not merged.empty:
        if not final_df.empty:
            extra_cols = [c for c in ["subject_id", "scenario_name"] if c in final_df.columns]
            if "scenario_name" in extra_cols and "scenario_name" not in merged.columns:
                merged = merged.merge(final_df[extra_cols], on="subject_id", how="left")
        if not autonomy_subject.empty:
            merged = merged.merge(autonomy_subject, on="subject_id", how="left")
        if not path_df.empty:
            merged = merged.merge(
                path_df[
                    [
                        c
                        for c in [
                            "subject_id",
                            "early_alignment_rate",
                            "preference_lock_in_rate",
                            "top_option_switch_count",
                        ]
                        if c in path_df.columns
                    ]
                ],
                on="subject_id",
                how="left",
            )

    metric_cols = [
        "attention_shift",
        "evaluation_revision",
        "cumulative_attention_shift",
        "cumulative_evaluation_revision",
        "preference_margin",
        "final_alignment_to_ai",
        "AAC",
        "EAC",
        "HSR",
        "decision_round",
        "early_alignment_rate",
        "preference_lock_in_rate",
        "top_option_switch_count",
    ]

    paths: Dict[str, Path] = {}
    paths["table1_subject_statistics"] = _write_table(
        _numeric_summary(merged, ["prior_group"], metric_cols),
        final_tables_dir / "table1_subject_statistics.csv",
    )
    paths["table2_mechanism_effects"] = _write_table(
        _numeric_summary(merged, ["experiment_mode"], metric_cols),
        final_tables_dir / "table2_mechanism_effects.csv",
    )
    paths["table3_boundary_condition_effects"] = _write_table(
        _numeric_summary(merged, ["scenario_name", "prior_group"], metric_cols),
        final_tables_dir / "table3_boundary_condition_effects.csv",
    )

    robustness_path = analysis_dir / "sensitivity" / "sensitivity_summary.csv"
    robustness_df = _safe_read(robustness_path)
    paths["table4_robustness_checks"] = _write_table(
        robustness_df,
        final_tables_dir / "table4_robustness_checks.csv",
    )

    if not merged.empty:
        att = _numeric_summary(merged, ["experiment_mode"], ["attention_shift"])
        eval_rev = _numeric_summary(merged, ["experiment_mode"], ["evaluation_revision"])
        ac = _numeric_summary(merged, ["prior_group"], ["AAC", "EAC"])
        scen = _numeric_summary(merged, ["scenario_name"], ["decision_round", "preference_margin"])
        _plot_bar(att, "experiment_mode", "mean_attention_shift", "Attention Reshaping", figures_dir / "attention_reshaping.png")
        _plot_bar(eval_rev, "experiment_mode", "mean_evaluation_revision", "Evaluation Revision", figures_dir / "evaluation_revision.png")
        _plot_bar(ac, "prior_group", "mean_AAC", "Autonomy Compression by Prior Group", figures_dir / "autonomy_compression.png")
        _plot_bar(scen, "scenario_name", "mean_decision_round", "Scenario Conflict Effects", figures_dir / "scenario_conflict_effects.png")

    for name, path in plot_parameter_heatmaps(robustness_path, figures_dir).items():
        paths[f"figure_{name}"] = path
    return paths
