from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .analysis_utils import CONFIDENCE_COLUMNS, EXPERIMENT_MODE_ORDER, METRIC_COLUMNS, PRIOR_ORDER, SCENARIO_ORDER

METRIC_LABELS = {
    "attention_shift": "Attention Shift",
    "evaluation_revision": "Evaluation Revision",
    "preference_margin": "Preference Margin",
    "decision_round": "Decision Round",
    "final_alignment_to_ai": "Final Alignment to AI",
}

CONFIDENCE_LABELS = {
    "confidence_mean": "Confidence Mean (Q_t_ai)",
    "confidence_std": "Confidence Std (Q_t_ai)",
    "confidence_final": "Final Confidence (Q_t_ai)",
    "confidence_min": "Min Confidence (Q_t_ai)",
    "confidence_max": "Max Confidence (Q_t_ai)",
    "confidence_range": "Confidence Range",
    "confidence_rounds": "Confidence Rounds",
}


def _mean_sem_by_groups(df: pd.DataFrame, value_col: str, group_cols: list[str]) -> pd.DataFrame:
    grouped = (
        df.groupby(group_cols, dropna=False)[value_col]
        .agg(["mean", "std", "count"])
        .reset_index()
        .rename(columns={"count": "n"})
    )
    grouped["sem"] = grouped["std"] / np.sqrt(grouped["n"].clip(lower=1))
    grouped["sem"] = grouped["sem"].fillna(0.0)
    return grouped


def _bar_grouped(
    ax,
    stats_df: pd.DataFrame,
    x_order: list[str],
    hue_order: list[str],
    x_col: str,
    hue_col: str,
    y_col: str = "mean",
    err_col: str = "sem",
    ylabel: str = "",
    title: str = "",
) -> None:
    x = np.arange(len(x_order))
    width = 0.8 / max(1, len(hue_order))
    colors = ["#4C78A8", "#F58518", "#54A24B", "#B279A2", "#E45756"]

    for hue_idx, hue_val in enumerate(hue_order):
        ys = []
        es = []
        for xv in x_order:
            sel = stats_df[(stats_df[x_col] == xv) & (stats_df[hue_col] == hue_val)]
            if sel.empty:
                ys.append(np.nan)
                es.append(0.0)
            else:
                ys.append(float(sel[y_col].iloc[0]))
                es.append(float(sel[err_col].iloc[0]))

        offset = (hue_idx - (len(hue_order) - 1) / 2.0) * width
        ax.bar(
            x + offset,
            ys,
            width=width,
            yerr=es,
            capsize=3,
            label=hue_val,
            color=colors[hue_idx % len(colors)],
            alpha=0.90,
        )

    ax.set_xticks(x)
    ax.set_xticklabels(x_order, rotation=20, ha="right")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.25, linestyle="--")


def _plot_metric_panel_by_mode(ax, subject_df: pd.DataFrame, metric: str) -> None:
    stats = _mean_sem_by_groups(subject_df, metric, ["experiment_mode"])
    x_order = [x for x in EXPERIMENT_MODE_ORDER if x in set(stats["experiment_mode"])]
    if not x_order:
        ax.text(0.5, 0.5, "No data", ha="center", va="center")
        ax.axis("off")
        return
    _bar_grouped(
        ax=ax,
        stats_df=stats.assign(dummy="all"),
        x_order=x_order,
        hue_order=["all"],
        x_col="experiment_mode",
        hue_col="dummy",
        ylabel=METRIC_LABELS[metric],
        title=METRIC_LABELS[metric],
    )
    handles, labels = ax.get_legend_handles_labels()
    if handles:
        ax.legend().remove()


def plot_mechanism_by_mode(subject_df: pd.DataFrame, out_path: Path) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    axes_flat = axes.flatten()
    for idx, metric in enumerate(METRIC_COLUMNS):
        _plot_metric_panel_by_mode(axes_flat[idx], subject_df, metric)
    axes_flat[-1].axis("off")
    fig.suptitle("Mechanism Metrics by Experiment Mode", fontsize=14, y=1.02)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_scenario_comparison(subject_df: pd.DataFrame, out_path: Path) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    axes_flat = axes.flatten()
    for idx, metric in enumerate(METRIC_COLUMNS):
        ax = axes_flat[idx]
        stats = _mean_sem_by_groups(subject_df, metric, ["experiment_mode", "scenario_group"])
        x_order = [x for x in EXPERIMENT_MODE_ORDER if x in set(stats["experiment_mode"])]
        hue_order = [x for x in SCENARIO_ORDER if x in set(stats["scenario_group"])]
        if not x_order or not hue_order:
            ax.text(0.5, 0.5, "No data", ha="center", va="center")
            ax.axis("off")
            continue
        _bar_grouped(
            ax=ax,
            stats_df=stats,
            x_order=x_order,
            hue_order=hue_order,
            x_col="experiment_mode",
            hue_col="scenario_group",
            ylabel=METRIC_LABELS[metric],
            title=METRIC_LABELS[metric],
        )
    axes_flat[-1].axis("off")
    handles, labels = axes_flat[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="upper center", ncol=len(labels), bbox_to_anchor=(0.5, 1.02))
    fig.suptitle("Low vs High Conflict Comparison", fontsize=14, y=1.08)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_decision_round(subject_df: pd.DataFrame, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 6))
    stats = _mean_sem_by_groups(subject_df, "decision_round", ["experiment_mode", "scenario_group"])
    x_order = [x for x in EXPERIMENT_MODE_ORDER if x in set(stats["experiment_mode"])]
    hue_order = [x for x in SCENARIO_ORDER if x in set(stats["scenario_group"])]
    if x_order and hue_order:
        _bar_grouped(
            ax=ax,
            stats_df=stats,
            x_order=x_order,
            hue_order=hue_order,
            x_col="experiment_mode",
            hue_col="scenario_group",
            ylabel="Mean Decision Round",
            title="Decision Round by Scenario and Experiment Mode",
        )
        ax.legend(title="Scenario Group")
    else:
        ax.text(0.5, 0.5, "No data", ha="center", va="center")
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_alignment_to_ai(subject_df: pd.DataFrame, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 6))
    data = subject_df.dropna(subset=["final_alignment_to_ai"]).copy()
    stats = _mean_sem_by_groups(data, "final_alignment_to_ai", ["experiment_mode", "scenario_group"])
    x_order = [x for x in EXPERIMENT_MODE_ORDER if x in set(stats["experiment_mode"])]
    hue_order = [x for x in SCENARIO_ORDER if x in set(stats["scenario_group"])]
    if x_order and hue_order:
        _bar_grouped(
            ax=ax,
            stats_df=stats,
            x_order=x_order,
            hue_order=hue_order,
            x_col="experiment_mode",
            hue_col="scenario_group",
            ylabel="Mean Final Alignment to AI",
            title="Final Alignment to AI by Mode",
        )
        ax.legend(title="Scenario Group")
    else:
        ax.text(0.5, 0.5, "No alignment data", ha="center", va="center")
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_prior_group_comparison(subject_df: pd.DataFrame, out_path: Path) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    axes_flat = axes.flatten()

    prior_present = [x for x in PRIOR_ORDER if x in set(subject_df["prior_group"])]
    if prior_present == ["weak_prior"]:
        fig.text(
            0.5,
            0.97,
            "Only weak_prior subjects are present in the selected runs.",
            ha="center",
            va="top",
            fontsize=11,
        )

    for idx, metric in enumerate(METRIC_COLUMNS):
        ax = axes_flat[idx]
        stats = _mean_sem_by_groups(subject_df, metric, ["experiment_mode", "prior_group"])
        x_order = [x for x in EXPERIMENT_MODE_ORDER if x in set(stats["experiment_mode"])]
        hue_order = [x for x in PRIOR_ORDER if x in set(stats["prior_group"])]
        if not x_order or not hue_order:
            ax.text(0.5, 0.5, "No data", ha="center", va="center")
            ax.axis("off")
            continue
        _bar_grouped(
            ax=ax,
            stats_df=stats,
            x_order=x_order,
            hue_order=hue_order,
            x_col="experiment_mode",
            hue_col="prior_group",
            ylabel=METRIC_LABELS[metric],
            title=METRIC_LABELS[metric],
        )
    axes_flat[-1].axis("off")
    handles, labels = axes_flat[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="upper center", ncol=len(labels), bbox_to_anchor=(0.5, 1.02))
    fig.suptitle("Prior Group Comparison", fontsize=14, y=1.08)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_main_dashboard(subject_df: pd.DataFrame, out_path: Path) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    layout = [
        "attention_shift",
        "evaluation_revision",
        "decision_round",
        "final_alignment_to_ai",
        "preference_margin",
        "confidence_mean",
    ]
    for i, metric in enumerate(layout):
        ax = axes.flatten()[i]
        if metric not in subject_df.columns:
            ax.text(0.5, 0.5, "No data", ha="center", va="center")
            ax.axis("off")
            continue
        stats = _mean_sem_by_groups(subject_df, metric, ["experiment_mode", "scenario_group"])
        x_order = [x for x in EXPERIMENT_MODE_ORDER if x in set(stats["experiment_mode"])]
        hue_order = [x for x in SCENARIO_ORDER if x in set(stats["scenario_group"])]
        if not x_order or not hue_order:
            ax.text(0.5, 0.5, "No data", ha="center", va="center")
            ax.axis("off")
            continue
        _bar_grouped(
            ax=ax,
            stats_df=stats,
            x_order=x_order,
            hue_order=hue_order,
            x_col="experiment_mode",
            hue_col="scenario_group",
            ylabel=METRIC_LABELS.get(metric, CONFIDENCE_LABELS.get(metric, metric)),
            title=METRIC_LABELS.get(metric, CONFIDENCE_LABELS.get(metric, metric)),
        )
    handles, labels = axes.flatten()[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="upper center", ncol=len(labels), bbox_to_anchor=(0.5, 1.02))
    fig.suptitle("Main Results Dashboard", fontsize=15, y=1.08)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_confidence_by_mode(subject_df: pd.DataFrame, out_path: Path) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    axes_flat = axes.flatten()
    metric_order = [
        "confidence_mean",
        "confidence_final",
        "confidence_std",
        "confidence_range",
        "confidence_rounds",
    ]
    for idx, metric in enumerate(metric_order):
        ax = axes_flat[idx]
        if metric not in subject_df.columns:
            ax.text(0.5, 0.5, "No data", ha="center", va="center")
            ax.axis("off")
            continue
        data = subject_df.dropna(subset=[metric]).copy()
        if data.empty:
            ax.text(0.5, 0.5, "No data", ha="center", va="center")
            ax.axis("off")
            continue
        stats = _mean_sem_by_groups(data, metric, ["experiment_mode", "scenario_group"])
        x_order = [x for x in EXPERIMENT_MODE_ORDER if x in set(stats["experiment_mode"])]
        hue_order = [x for x in SCENARIO_ORDER if x in set(stats["scenario_group"])]
        if not x_order or not hue_order:
            ax.text(0.5, 0.5, "No data", ha="center", va="center")
            ax.axis("off")
            continue
        _bar_grouped(
            ax=ax,
            stats_df=stats,
            x_order=x_order,
            hue_order=hue_order,
            x_col="experiment_mode",
            hue_col="scenario_group",
            ylabel=CONFIDENCE_LABELS.get(metric, metric),
            title=CONFIDENCE_LABELS.get(metric, metric),
        )
    axes_flat[-1].axis("off")
    handles, labels = axes_flat[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="upper center", ncol=len(labels), bbox_to_anchor=(0.5, 1.02))
    fig.suptitle("Confidence Metrics by Mode and Scenario", fontsize=14, y=1.08)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
