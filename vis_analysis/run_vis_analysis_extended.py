from __future__ import annotations

import argparse
import ast
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
from matplotlib.colors import Normalize, TwoSlopeNorm
import numpy as np
import pandas as pd

plt.rcParams.update(
    {
        "font.family": "Times New Roman",
        "font.serif": ["Times New Roman"],
        "font.size": 12,
        "axes.titlesize": 13,
        "axes.labelsize": 12,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.fontsize": 10,
        "legend.title_fontsize": 11,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)

try:
    from scipy import stats as scipy_stats
except Exception:  # pragma: no cover
    scipy_stats = None

try:
    import statsmodels.api as sm
except Exception:  # pragma: no cover
    sm = None


SCENARIO_ORDER = ["low_conflict", "high_conflict"]
MODE_ORDER = ["human_only", "attention_only", "evaluation_only", "full_ai"]
PRIOR_ORDER = ["weak_prior", "strong_prior"]
ATTRS = ["health", "social", "achievement", "emotion", "resource"]
OPTIONS = ["Option_A", "Option_B", "Option_C"]
CORE_METRICS = [
    "attention_shift",
    "evaluation_revision",
    "decision_round",
    "preference_margin",
    "final_alignment_to_ai",
]
CONF_METRICS = [
    "mean_ai_confidence",
    "confidence_volatility",
    "confidence_final",
    "confidence_weighted_attention_pull",
    "confidence_uncertainty_component",
]

MODE_COLORS = {
    "human_only": "#1f77b4",
    "attention_only": "#ff7f0e",
    "evaluation_only": "#2ca02c",
    "full_ai": "#d62728",
}

SCENARIO_COLORS = {
    "low_conflict": "#4C78A8",
    "high_conflict": "#F58518",
}

PRIOR_COLORS = {
    "weak_prior": "#4C78A8",
    "strong_prior": "#F58518",
}

OPTION_COLORS = {
    "Option_A": "#1f77b4",
    "Option_B": "#ff7f0e",
    "Option_C": "#2ca02c",
}

ATTRIBUTE_COLORS = {
    "health": "#1f77b4",
    "social": "#ff7f0e",
    "achievement": "#2ca02c",
    "emotion": "#d62728",
    "resource": "#9467bd",
}

ALT_MODE_COLORS = {
    "human_only": "#5B6C7D",
    "attention_only": "#C28B45",
    "evaluation_only": "#5F927A",
    "full_ai": "#A75D5D",
}

ALT_SCENARIO_COLORS = {
    "low_conflict": "#6E8FAF",
    "high_conflict": "#D49B64",
}

ALT_PRIOR_COLORS = {
    "weak_prior": "#708DA6",
    "strong_prior": "#C69A6D",
}

MODE_SHORT = {
    "human_only": "HO",
    "attention_only": "AO",
    "evaluation_only": "EO",
    "full_ai": "FA",
}

SCENARIO_SHORT = {
    "low_conflict": "LC",
    "high_conflict": "HC",
}

PRIOR_SHORT = {
    "weak_prior": "WP",
    "strong_prior": "SP",
}

OPTION_SHORT = {
    "Option_A": "OA",
    "Option_B": "OB",
    "Option_C": "OC",
}

ATTRIBUTE_SHORT = {
    "health": "Health",
    "social": "Social",
    "achievement": "Achievement",
    "emotion": "Emotion",
    "resource": "Resource",
}

FALLBACK_COLOR = "#999999"
COLOR_FALLBACK_WARNINGS: list[str] = []
VIOLIN_WARNINGS: list[str] = []


def _get_color(category: str, palette_type: str) -> str:
    key = str(category).strip()
    palette_map = {
        "mode": MODE_COLORS,
        "scenario": SCENARIO_COLORS,
        "prior": PRIOR_COLORS,
        "option": OPTION_COLORS,
        "attribute": ATTRIBUTE_COLORS,
    }
    palette = palette_map.get(str(palette_type).strip().lower(), {})
    if key in palette:
        return palette[key]
    warn = f"Unknown color category '{key}' for palette_type='{palette_type}', fallback={FALLBACK_COLOR}"
    if warn not in COLOR_FALLBACK_WARNINGS:
        COLOR_FALLBACK_WARNINGS.append(warn)
    return FALLBACK_COLOR


def _infer_palette_type_from_hue(hue_col: str) -> str:
    key = str(hue_col).strip().lower()
    if key == "experiment_mode":
        return "mode"
    if key == "scenario_group":
        return "scenario"
    if key in {"prior_group_fixed", "prior_group"}:
        return "prior"
    if key == "option":
        return "option"
    if key == "attribute":
        return "attribute"
    return "mode"


def _short_label(category: Any, palette_type: str) -> str:
    key = str(category).strip()
    maps = {
        "mode": MODE_SHORT,
        "scenario": SCENARIO_SHORT,
        "prior": PRIOR_SHORT,
        "option": OPTION_SHORT,
        "attribute": ATTRIBUTE_SHORT,
    }
    return maps.get(str(palette_type).strip().lower(), {}).get(key, key)


def _short_label_by_col(category: Any, col_name: str) -> str:
    return _short_label(category, _infer_palette_type_from_hue(col_name))


def _pretty_label(text: Any) -> str:
    raw = str(text).strip()
    if not raw:
        return raw
    pieces = []
    for part in raw.split(" "):
        if "_" in part:
            pieces.append("_".join(token[:1].upper() + token[1:] for token in part.split("_") if token))
        else:
            pieces.append(part[:1].upper() + part[1:])
    return " ".join(pieces)


def _pretty_panel_title(text: Any) -> str:
    raw = str(text).strip()
    if raw.lower().startswith("panel ") and "." in raw:
        prefix, rest = raw.split(".", 1)
        return f"{prefix.strip()}. {_pretty_label(rest.strip())}"
    return _pretty_label(raw)


def _label_metric_axis(ax: Any, xlabel: Any | None = None, ylabel: Any | None = None) -> None:
    if xlabel is not None:
        ax.set_xlabel(_pretty_label(xlabel))
    if ylabel is not None:
        ax.set_ylabel(_pretty_label(ylabel))


def _safe_violinplot(
    ax: Any,
    groups: list[np.ndarray],
    positions: list[float],
    labels: list[str],
    palette_type: str,
    context: str,
    metric: str,
) -> None:
    for arr, pos, label in zip(groups, positions, labels):
        vals = pd.to_numeric(pd.Series(arr), errors="coerce").dropna().to_numpy(dtype=float)
        color = _get_color(label, palette_type)
        if vals.size == 0:
            VIOLIN_WARNINGS.append(f"{context}|{metric}|{label}|empty_group")
            continue
        if vals.size < 2:
            ax.scatter([pos], [float(vals[0])], s=18, color=color, alpha=0.85)
            VIOLIN_WARNINGS.append(f"{context}|{metric}|{label}|single_value_group")
            continue
        if float(np.var(vals, ddof=1)) <= 1e-12:
            ax.scatter(np.full(vals.size, pos), vals, s=10, color=color, alpha=0.55)
            ax.hlines(y=float(np.mean(vals)), xmin=pos - 0.22, xmax=pos + 0.22, color=color, linewidth=2.0)
            VIOLIN_WARNINGS.append(f"{context}|{metric}|{label}|zero_variance_group")
            continue
        violin = ax.violinplot([vals], positions=[pos], widths=0.8, showmeans=True, showextrema=False)
        for body in violin.get("bodies", []):
            body.set_facecolor(color)
            body.set_edgecolor(color)
            body.set_alpha(0.35)


@dataclass
class RunData:
    folder: Path
    scenario_group: str
    experiment_mode: str
    scenario_name: str
    feedback_mode: str
    uncertainty_mode: str
    final_df: pd.DataFrame
    mech_df: pd.DataFrame
    traj_df: pd.DataFrame
    ai_df: pd.DataFrame
    config: dict[str, Any]
    missing_files: list[str]


def _safe_read_csv(path: Path) -> pd.DataFrame:
    try:
        return pd.read_csv(path)
    except Exception:
        return pd.DataFrame()


def _safe_float_array(value: Any) -> np.ndarray | None:
    if isinstance(value, (list, tuple, np.ndarray)):
        try:
            return np.asarray(value, dtype=float)
        except Exception:
            return None
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        try:
            return np.asarray(ast.literal_eval(text), dtype=float)
        except Exception:
            return None
    return None


def _load_config(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _infer_from_folder_name(name: str) -> tuple[str, str]:
    text = name.lower()
    scenario = "high_conflict" if "high_conflict" in text or "-high-" in text else "low_conflict"
    mode = "full_ai"
    for m in MODE_ORDER:
        if m in text:
            mode = m
            break
    return scenario, mode


def _ensure_dirs(base: Path) -> dict[str, Path]:
    dirs = {
        "root": base,
        "csv": base / "csv",
        "tables": base / "tables",
        "report": base / "report",
        "fig_main": base / "figures" / "main_text",
        "fig_appendix": base / "figures" / "appendix",
        "fig_diag": base / "figures" / "diagnostics",
        "fig_diag_scatter": base / "figures" / "diagnostics" / "scatter",
        "fig_traj": base / "figures" / "trajectories",
        "fig_conf": base / "figures" / "confidence",
        "fig_mod": base / "figures" / "moderation",
        "fig_dist": base / "figures" / "distributions",
        "fig_heat": base / "figures" / "heatmaps",
        "fig_eff": base / "figures" / "effect_sizes",
        "fig_appendix_attr": base / "figures" / "appendix" / "attributes",
        "fig_appendix_opt": base / "figures" / "appendix" / "options",
    }
    for p in dirs.values():
        p.mkdir(parents=True, exist_ok=True)
    return dirs


def _save_csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8-sig")


def _save_fig(fig: plt.Figure, stem: Path) -> tuple[Path, Path]:
    png = stem.with_suffix(".png")
    pdf = stem.with_suffix(".pdf")
    fig.savefig(png, dpi=300, bbox_inches="tight")
    fig.savefig(pdf, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return png, pdf


def _save_fig_no_title(fig: plt.Figure, stem: Path) -> tuple[Path, Path]:
    """Save a title-free duplicate while preserving the live figure state."""
    png = stem.with_name(f"{stem.name}_no_title").with_suffix(".png")
    pdf = stem.with_name(f"{stem.name}_no_title").with_suffix(".pdf")
    original_titles = [ax.get_title() for ax in fig.axes]
    try:
        for ax in fig.axes:
            ax.set_title("")
        fig.savefig(png, dpi=300, bbox_inches="tight")
        fig.savefig(pdf, dpi=300, bbox_inches="tight")
    finally:
        for ax, title in zip(fig.axes, original_titles):
            ax.set_title(title)
    return png, pdf


def _ordered_values(series: pd.Series, order: list[str]) -> list[str]:
    present = set(series.dropna().astype(str).tolist())
    return [x for x in order if x in present]


def _agg_with_ci(df: pd.DataFrame, by: list[str], metric: str) -> pd.DataFrame:
    d = df.copy()
    d[metric] = pd.to_numeric(d[metric], errors="coerce")
    d = d.dropna(subset=[metric]).copy()
    if d.empty:
        return pd.DataFrame(columns=by + [metric, "mean", "sd", "n", "se", "ci_low", "ci_high"])
    g = (
        d.groupby(by, dropna=False)[metric]
        .agg(["mean", "std", "count"])
        .reset_index()
        .rename(columns={"std": "sd", "count": "n"})
    )
    g["se"] = g["sd"] / np.sqrt(g["n"].clip(lower=1))
    g["se"] = g["se"].fillna(0.0)
    g["ci_low"] = g["mean"] - 1.96 * g["se"]
    g["ci_high"] = g["mean"] + 1.96 * g["se"]
    g["metric"] = metric
    return g


def _point_with_ci(
    ax: Any,
    stats: pd.DataFrame,
    x_col: str,
    hue_col: str,
    y_col: str,
    title: str,
    ylabel: str,
    x_order: list[str],
    hue_order: list[str],
) -> None:
    if stats.empty:
        ax.text(0.5, 0.5, "No data", ha="center", va="center")
        ax.axis("off")
        return
    x_pos = {x: i for i, x in enumerate(x_order)}
    palette_type = _infer_palette_type_from_hue(hue_col)
    x_palette_type = _infer_palette_type_from_hue(x_col)
    for i, h in enumerate(hue_order):
        dd = stats[stats[hue_col] == h].copy()
        if dd.empty:
            continue
        xs = []
        ys = []
        yerr_low = []
        yerr_high = []
        for x in x_order:
            row = dd[dd[x_col] == x]
            if row.empty:
                continue
            xv = x_pos[x] + (i - (len(hue_order) - 1) / 2.0) * 0.12
            mean = float(row["mean"].iloc[0])
            ci_low = float(row["ci_low"].iloc[0])
            ci_high = float(row["ci_high"].iloc[0])
            xs.append(xv)
            ys.append(mean)
            yerr_low.append(mean - ci_low)
            yerr_high.append(ci_high - mean)
        if not xs:
            continue
        ax.errorbar(
            xs,
            ys,
            yerr=np.vstack([yerr_low, yerr_high]),
            fmt="o-",
            capsize=3,
            linewidth=1.5,
            markersize=4.5,
            color=_get_color(str(h), palette_type),
            label=_short_label(h, palette_type),
            alpha=0.95,
        )
    ax.set_xticks(list(x_pos.values()))
    ax.set_xticklabels([_short_label(x, x_palette_type) for x in x_order], rotation=0, ha="center")
    ax.set_title(_pretty_panel_title(title))
    ax.set_ylabel(_pretty_label(ylabel))
    ax.grid(axis="y", linestyle="--", alpha=0.25)


def _bar_with_ci(
    ax: Any,
    stats: pd.DataFrame,
    x_col: str,
    hue_col: str,
    title: str,
    ylabel: str,
    x_order: list[str],
    hue_order: list[str],
) -> None:
    if stats.empty:
        ax.text(0.5, 0.5, "No data", ha="center", va="center")
        ax.axis("off")
        return
    x = np.arange(len(x_order))
    width = 0.8 / max(1, len(hue_order))
    palette_type = _infer_palette_type_from_hue(hue_col)
    x_palette_type = _infer_palette_type_from_hue(x_col)
    for i, h in enumerate(hue_order):
        ys = []
        es = []
        for xv in x_order:
            row = stats[(stats[x_col] == xv) & (stats[hue_col] == h)]
            if row.empty:
                ys.append(np.nan)
                es.append(0.0)
            else:
                ys.append(float(row["mean"].iloc[0]))
                es.append(float(row["ci_high"].iloc[0] - row["mean"].iloc[0]))
        offset = (i - (len(hue_order) - 1) / 2.0) * width
        ax.bar(
            x + offset,
            ys,
            width=width,
            yerr=es,
            capsize=3,
            color=_get_color(str(h), palette_type),
            alpha=1.0,
            edgecolor=_get_color(str(h), palette_type),
            linewidth=0.4,
            antialiased=False,
            label=_short_label(h, palette_type),
            error_kw={"elinewidth": 1.0, "capthick": 1.0},
        )
    ax.set_xticks(x)
    ax.set_xticklabels([_short_label(x, x_palette_type) for x in x_order], rotation=0, ha="center")
    ax.set_title(_pretty_panel_title(title))
    ax.set_ylabel(_pretty_label(ylabel))
    ax.grid(axis="y", linestyle="--", alpha=0.25)


def _register_fig(
    fig_idx: list[dict[str, Any]],
    figure_id: str,
    title: str,
    placement: str,
    question: str,
    png: Path,
    pdf: Path,
    csv: Path,
    status: str = "generated",
) -> None:
    fig_idx.append(
        {
            "figure_id": figure_id,
            "title": title,
            "placement": placement,
            "theoretical_question": question,
            "png": str(png),
            "pdf": str(pdf),
            "csv": str(csv),
            "status": status,
        }
    )


def _scenario_mode_mean(df: pd.DataFrame, metrics: list[str]) -> pd.DataFrame:
    d = df.copy()
    for metric in metrics:
        d[metric] = pd.to_numeric(d[metric], errors="coerce")
    return (
        d.groupby(["scenario_group", "experiment_mode"], dropna=False)[metrics]
        .mean()
        .reset_index()
    )


def _metric_minmax(values: pd.Series) -> pd.Series:
    v = pd.to_numeric(values, errors="coerce")
    lo = v.min()
    hi = v.max()
    if not np.isfinite(lo) or not np.isfinite(hi) or abs(float(hi - lo)) <= 1e-12:
        return pd.Series(np.full(len(v), 0.5), index=v.index)
    return (v - lo) / (hi - lo)


def _draw_annotated_matrix(ax: Any, matrix: pd.DataFrame, cmap: str = "viridis") -> None:
    arr = matrix.to_numpy(dtype=float)
    im = ax.imshow(arr, cmap=cmap, aspect="auto")
    ax.set_xticks(range(len(matrix.columns)))
    ax.set_xticklabels([str(c) for c in matrix.columns], rotation=0, ha="center")
    ax.set_yticks(range(len(matrix.index)))
    ax.set_yticklabels([str(i) for i in matrix.index])
    for y in range(arr.shape[0]):
        for x in range(arr.shape[1]):
            if np.isfinite(arr[y, x]):
                ax.text(x, y, f"{arr[y, x]:.2f}", ha="center", va="center", fontsize=9, color="white")
    return im


def _horizontal_ci_by_scenario(
    ax: Any,
    stats: pd.DataFrame,
    metric: str,
    mode_order: list[str] | None = None,
    scenario_order: list[str] | None = None,
) -> None:
    modes = mode_order or MODE_ORDER
    scenarios = scenario_order or SCENARIO_ORDER
    y_pos = np.arange(len(modes))
    offsets = {"low_conflict": -0.13, "high_conflict": 0.13}
    for scenario in scenarios:
        ds = stats[(stats["metric"] == metric) & (stats["scenario_group"] == scenario)].copy()
        xs, ys, xerr_low, xerr_high = [], [], [], []
        for i, mode in enumerate(modes):
            row = ds[ds["experiment_mode"] == mode]
            if row.empty:
                continue
            mean = float(row["mean"].iloc[0])
            xs.append(mean)
            ys.append(i + offsets.get(scenario, 0.0))
            xerr_low.append(mean - float(row["ci_low"].iloc[0]))
            xerr_high.append(float(row["ci_high"].iloc[0]) - mean)
        if xs:
            ax.errorbar(
                xs,
                ys,
                xerr=np.vstack([xerr_low, xerr_high]),
                fmt="o",
                capsize=3,
                markersize=5,
                linewidth=1.2,
                color=_get_color(scenario, "scenario"),
                label=_short_label(scenario, "scenario"),
            )
    ax.axvline(0, color="#333333", linewidth=0.8, alpha=0.45)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([_short_label(m, "mode") for m in modes])
    ax.set_xlabel("Mean With 95% CI")
    ax.grid(axis="x", linestyle="--", alpha=0.22)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def _alt_color(category: Any, palette_type: str) -> str:
    key = str(category).strip()
    if palette_type == "mode":
        return ALT_MODE_COLORS.get(key, FALLBACK_COLOR)
    if palette_type == "scenario":
        return ALT_SCENARIO_COLORS.get(key, FALLBACK_COLOR)
    if palette_type == "prior":
        return ALT_PRIOR_COLORS.get(key, FALLBACK_COLOR)
    return _get_color(key, palette_type)


def _style_alt_ax(ax: Any, grid_axis: str = "x") -> None:
    ax.set_facecolor("#FBFBF8")
    if grid_axis != "none":
        ax.grid(axis=grid_axis, linestyle="-", color="#E6E2D8", linewidth=0.7, alpha=0.75)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#C8C3B8")
    ax.spines["bottom"].set_color("#C8C3B8")
    ax.tick_params(colors="#333333", labelsize=10)


def _alt_panel_label(
    ax: Any,
    label: str,
    text: str,
    *,
    text_fontsize: int = 9,
    text_fontweight: str = "normal",
) -> None:
    ax.text(
        0.0,
        1.04,
        label,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=12,
        fontweight="bold",
        color="#222222",
    )
    ax.text(
        0.22,
        1.04,
        text,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=text_fontsize,
        fontweight=text_fontweight,
        color="#333333",
    )


def _scenario_ci_points(
    ax: Any,
    stats: pd.DataFrame,
    metric: str,
    mode_order: list[str] | None = None,
    scenario_order: list[str] | None = None,
    show_ylabels: bool = True,
    zero_line: bool = True,
) -> None:
    modes = mode_order or MODE_ORDER
    scenarios = scenario_order or SCENARIO_ORDER
    y_pos = np.arange(len(modes))
    offsets = {"low_conflict": -0.14, "high_conflict": 0.14}
    for i, mode in enumerate(modes):
        ax.axhspan(i - 0.5, i + 0.5, color="#F4F1EA" if i % 2 == 0 else "#FFFFFF", zorder=0)
    for scenario in scenarios:
        ds = stats[(stats["metric"] == metric) & (stats["scenario_group"] == scenario)].copy()
        for i, mode in enumerate(modes):
            row = ds[ds["experiment_mode"] == mode]
            if row.empty:
                continue
            mean = float(row["mean"].iloc[0])
            ci_low = float(row["ci_low"].iloc[0])
            ci_high = float(row["ci_high"].iloc[0])
            yy = i + offsets.get(scenario, 0.0)
            ax.plot([ci_low, ci_high], [yy, yy], color=_alt_color(scenario, "scenario"), linewidth=1.4, solid_capstyle="round")
            ax.scatter(
                mean,
                yy,
                s=34,
                color=_alt_color(scenario, "scenario"),
                edgecolor="white",
                linewidth=0.7,
                zorder=3,
                label=_short_label(scenario, "scenario") if i == 0 else "",
            )
    if zero_line:
        ax.axvline(0, color="#2F2F2F", linewidth=0.75, alpha=0.45)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([_short_label(m, "mode") for m in modes] if show_ylabels else [])
    ax.invert_yaxis()
    _style_alt_ax(ax, grid_axis="x")


def _add_mode_strip(ax: Any, modes: list[str], orientation: str = "y") -> None:
    if orientation == "y":
        for i, mode in enumerate(modes):
            ax.scatter(
                -0.035,
                i,
                transform=ax.get_yaxis_transform(),
                s=28,
                color=_alt_color(mode, "mode"),
                clip_on=False,
                linewidth=0,
            )


def _alt_condition_matrix_panel(
    ax: Any,
    stats: pd.DataFrame,
    metric: str,
    row_order: list[str],
    col_order: list[str],
    row_palette: str,
    col_palette: str,
    panel_label: str,
    panel_title: str,
    cmap_name: str = "cividis",
) -> Any:
    d = stats[stats["metric"] == metric].copy()
    means = pd.to_numeric(d["mean"], errors="coerce")
    lows = pd.to_numeric(d["ci_low"], errors="coerce")
    highs = pd.to_numeric(d["ci_high"], errors="coerce")
    finite = pd.concat([means, lows, highs], ignore_index=True).dropna()
    if finite.empty:
        ax.text(0.5, 0.5, "No data", ha="center", va="center", transform=ax.transAxes)
        ax.axis("off")
        return None
    lo = float(finite.min())
    hi = float(finite.max())
    if abs(hi - lo) <= 1e-12:
        lo -= 0.5
        hi += 0.5
    if lo < 0 < hi:
        lim = max(abs(lo), abs(hi))
        norm = TwoSlopeNorm(vmin=-lim, vcenter=0.0, vmax=lim)
        cmap = plt.get_cmap("RdBu_r").copy()
    else:
        norm = Normalize(vmin=lo, vmax=hi)
        cmap = plt.get_cmap(cmap_name).copy()
    cmap.set_bad("#F3F1EC")

    mat = np.full((len(row_order), len(col_order)), np.nan)
    lookup: dict[tuple[str, str], pd.Series] = {}
    for i, row_key in enumerate(row_order):
        for j, col_key in enumerate(col_order):
            rr = d[(d["experiment_mode"] == row_key) & (d["scenario_group"] == col_key)]
            if rr.empty and "prior_group_fixed" in d.columns:
                rr = d[(d["experiment_mode"] == row_key) & (d["prior_group_fixed"] == col_key)]
            if rr.empty:
                continue
            lookup[(row_key, col_key)] = rr.iloc[0]
            mat[i, j] = float(rr["mean"].iloc[0])

    im = ax.imshow(np.ma.masked_invalid(mat), cmap=cmap, norm=norm, aspect="auto")
    ax.set_xticks(range(len(col_order)))
    ax.set_xticklabels([_short_label(c, col_palette) for c in col_order])
    ax.set_yticks(range(len(row_order)))
    ax.set_yticklabels([_short_label(r, row_palette) for r in row_order])
    ax.set_xlim(-0.5, len(col_order) - 0.5)
    ax.set_ylim(len(row_order) - 0.5, -0.5)

    for i, row_key in enumerate(row_order):
        for j, col_key in enumerate(col_order):
            rr = lookup.get((row_key, col_key))
            if rr is None:
                ax.text(j, i, "NA", ha="center", va="center", fontsize=9, color="#777777")
                continue
            mean = float(rr["mean"])
            ci_low = float(rr["ci_low"])
            ci_high = float(rr["ci_high"])
            x0 = j - 0.36 + 0.72 * float(norm(ci_low))
            x1 = j - 0.36 + 0.72 * float(norm(ci_high))
            xm = j - 0.36 + 0.72 * float(norm(mean))
            ax.plot([x0, x1], [i + 0.27, i + 0.27], color="#222222", linewidth=1.15, solid_capstyle="round")
            ax.scatter(xm, i + 0.27, s=15, color="#222222", edgecolor="white", linewidth=0.35, zorder=4)
            text_color = "white" if float(norm(mean)) < 0.45 else "#1F1F1F"
            ax.text(j, i - 0.10, f"{mean:.2f}", ha="center", va="center", fontsize=10, color=text_color)

    ax.set_xticks(np.arange(-0.5, len(col_order), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(row_order), 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=1.2)
    ax.tick_params(which="minor", bottom=False, left=False)
    ax.tick_params(axis="both", length=0, labelsize=10)
    _alt_panel_label(ax, panel_label, panel_title)
    ax.set_facecolor("#FBFBF8")
    for spine in ax.spines.values():
        spine.set_visible(False)
    return im


def _load_runs(root: Path) -> tuple[list[RunData], list[str]]:
    runs: list[RunData] = []
    warnings: list[str] = []
    folders = [p for p in root.iterdir() if p.is_dir() and p.name.lower().startswith("output")]
    for folder in sorted(folders):
        scenario_group, mode = _infer_from_folder_name(folder.name)
        f_final = folder / "final_results" / "final_results.csv"
        f_mech = folder / "analysis" / "mechanism_metrics.csv"
        f_traj = folder / "trajectory_logs" / "trajectory_logs.csv"
        f_ai = folder / "ai_logs" / "ai_logs.csv"
        f_cfg = folder / "config_used.json"
        missing = []
        for fp in [f_final, f_mech, f_traj, f_ai, f_cfg]:
            if not fp.exists():
                missing.append(str(fp.relative_to(folder)))
        if missing:
            warnings.append(f"{folder.name}: missing files: {', '.join(missing)}")
        payload = _load_config(f_cfg)
        cfg = payload.get("config", {}) if isinstance(payload, dict) else {}
        scenario_name = str(cfg.get("scenario_name", "wellbeing_high_conflict" if scenario_group == "high_conflict" else "wellbeing_default"))
        runs.append(
            RunData(
                folder=folder,
                scenario_group=scenario_group,
                experiment_mode=mode,
                scenario_name=scenario_name,
                feedback_mode=str(cfg.get("feedback_mode", "")),
                uncertainty_mode=str(cfg.get("uncertainty_mode", "")),
                final_df=_safe_read_csv(f_final),
                mech_df=_safe_read_csv(f_mech),
                traj_df=_safe_read_csv(f_traj),
                ai_df=_safe_read_csv(f_ai),
                config=cfg,
                missing_files=missing,
            )
        )
    return runs, warnings


def _extract_uncertainty_row_mean(row: pd.Series) -> float:
    cols = [c for c in row.index if c.startswith("U_t_h_Option_")]
    vals = []
    for c in cols:
        v = pd.to_numeric(pd.Series([row[c]]), errors="coerce").iloc[0]
        if np.isfinite(v):
            vals.append(float(v))
    if not vals:
        return np.nan
    return float(np.mean(vals))


def _extract_sigma_noise_row_mean(value: Any) -> float:
    arr = _safe_float_array(value)
    if arr is None:
        return np.nan
    arr = arr.reshape(-1)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return np.nan
    return float(np.mean(np.abs(arr)))


def _subject_confidence_metrics(ai_df: pd.DataFrame, traj_df: pd.DataFrame) -> pd.DataFrame:
    out_cols = [
        "subject_id",
        "mean_ai_confidence",
        "confidence_volatility",
        "confidence_final",
        "confidence_weighted_attention_pull",
        "confidence_uncertainty_component",
        "mean_uncertainty",
        "mean_sigma_noise",
        "confidence_uncertainty_relation",
    ]
    source = traj_df if ("Q_t_ai" in traj_df.columns and "subject_id" in traj_df.columns) else ai_df
    if source.empty or "subject_id" not in source.columns or "Q_t_ai" not in source.columns:
        return pd.DataFrame(columns=out_cols)
    s = source.copy()
    s["subject_id"] = pd.to_numeric(s["subject_id"], errors="coerce")
    s["Q_t_ai"] = pd.to_numeric(s["Q_t_ai"], errors="coerce")
    if "round_t" in s.columns:
        s["round_t"] = pd.to_numeric(s["round_t"], errors="coerce")
    else:
        s["round_t"] = np.nan
    s = s.dropna(subset=["subject_id", "Q_t_ai"]).copy()
    if s.empty:
        return pd.DataFrame(columns=out_cols)
    s["subject_id"] = s["subject_id"].astype(int)
    g = (
        s.groupby("subject_id", dropna=False)["Q_t_ai"]
        .agg(["mean", "std"])
        .reset_index()
        .rename(columns={"mean": "mean_ai_confidence", "std": "confidence_volatility"})
    )
    g["confidence_volatility"] = g["confidence_volatility"].fillna(0.0)
    g["confidence_uncertainty_component"] = 1.0 - g["mean_ai_confidence"]
    s2 = s.sort_values(["subject_id", "round_t"], kind="stable")
    tail = s2.groupby("subject_id", dropna=False).tail(1)[["subject_id", "Q_t_ai"]].rename(columns={"Q_t_ai": "confidence_final"})
    g = g.merge(tail, on="subject_id", how="left")

    if not traj_df.empty:
        t = traj_df.copy()
        t["subject_id"] = pd.to_numeric(t["subject_id"], errors="coerce")
        t["Q_t_ai"] = pd.to_numeric(t.get("Q_t_ai"), errors="coerce")
        t = t.dropna(subset=["subject_id", "Q_t_ai"]).copy()
        t["subject_id"] = t["subject_id"].astype(int)
        a_cols = [f"A_t_ai_{a}" for a in ATTRS]
        w_cols = [f"W_t_h_{a}" for a in ATTRS]
        if all(c in t.columns for c in a_cols + w_cols):
            for c in a_cols + w_cols:
                t[c] = pd.to_numeric(t[c], errors="coerce")
            a = t[a_cols].to_numpy(dtype=float)
            w = t[w_cols].to_numpy(dtype=float)
            t["confidence_weighted_attention_pull"] = t["Q_t_ai"] * np.linalg.norm(a - w, axis=1)
            pull = t.groupby("subject_id", dropna=False)["confidence_weighted_attention_pull"].mean().reset_index()
            g = g.merge(pull, on="subject_id", how="left")
        else:
            g["confidence_weighted_attention_pull"] = np.nan

        if any(c.startswith("U_t_h_Option_") for c in t.columns):
            t["uncertainty_row_mean"] = t.apply(_extract_uncertainty_row_mean, axis=1)
            u = t.groupby("subject_id", dropna=False)["uncertainty_row_mean"].mean().reset_index().rename(columns={"uncertainty_row_mean": "mean_uncertainty"})
            g = g.merge(u, on="subject_id", how="left")
            rel_rows = []
            for sid, d in t.groupby("subject_id", dropna=False):
                q = pd.to_numeric(d["Q_t_ai"], errors="coerce").to_numpy(dtype=float)
                uvals = pd.to_numeric(d["uncertainty_row_mean"], errors="coerce").to_numpy(dtype=float)
                mask = np.isfinite(q) & np.isfinite(uvals)
                if mask.sum() >= 3 and np.std(q[mask]) > 1e-12 and np.std(uvals[mask]) > 1e-12:
                    rel = float(np.corrcoef(q[mask], uvals[mask])[0, 1])
                else:
                    rel = np.nan
                rel_rows.append({"subject_id": int(sid), "confidence_uncertainty_relation": rel})
            g = g.merge(pd.DataFrame(rel_rows), on="subject_id", how="left")
        else:
            g["mean_uncertainty"] = np.nan
            g["confidence_uncertainty_relation"] = np.nan

        if "epsilon_t" in t.columns:
            t["sigma_noise_row_mean"] = t["epsilon_t"].apply(_extract_sigma_noise_row_mean)
            e = t.groupby("subject_id", dropna=False)["sigma_noise_row_mean"].mean().reset_index().rename(columns={"sigma_noise_row_mean": "mean_sigma_noise"})
            g = g.merge(e, on="subject_id", how="left")
        else:
            g["mean_sigma_noise"] = np.nan
    else:
        g["confidence_weighted_attention_pull"] = np.nan
        g["mean_uncertainty"] = np.nan
        g["mean_sigma_noise"] = np.nan
        g["confidence_uncertainty_relation"] = np.nan

    for c in out_cols:
        if c not in g.columns:
            g[c] = np.nan
    return g[out_cols].copy()


def _build_subject_level_extended(runs: list[RunData]) -> pd.DataFrame:
    rows: list[pd.DataFrame] = []
    for run in runs:
        ids: set[int] = set()
        for df in [run.final_df, run.mech_df, run.traj_df, run.ai_df]:
            if "subject_id" in df.columns:
                vals = pd.to_numeric(df["subject_id"], errors="coerce").dropna().astype(int).tolist()
                ids.update(vals)
        if not ids:
            continue
        base = pd.DataFrame({"subject_id": sorted(ids)})

        if not run.final_df.empty:
            f = run.final_df.copy()
            f["subject_id"] = pd.to_numeric(f["subject_id"], errors="coerce")
            f = f.dropna(subset=["subject_id"]).copy()
            f["subject_id"] = f["subject_id"].astype(int)
            keep = [
                "subject_id",
                "decision_round",
                "final_choice",
                "max_preference",
                "prior_group",
                "prior_certainty_score",
                "scenario_name",
                "experiment_mode",
            ]
            for c in keep:
                if c not in f.columns:
                    f[c] = np.nan
            f = f[keep].drop_duplicates("subject_id", keep="last")
            base = base.merge(f, on="subject_id", how="left")

        if not run.mech_df.empty:
            m = run.mech_df.copy()
            m["subject_id"] = pd.to_numeric(m["subject_id"], errors="coerce")
            m = m.dropna(subset=["subject_id"]).copy()
            m["subject_id"] = m["subject_id"].astype(int)
            keep = [
                "subject_id",
                "attention_shift",
                "evaluation_revision",
                "preference_margin",
                "final_alignment_to_ai",
                "decision_stability",
                "decision_round",
                "prior_group",
                "prior_certainty_score",
            ]
            for c in keep:
                if c not in m.columns:
                    m[c] = np.nan
            m = m[keep].drop_duplicates("subject_id", keep="last")
            base = base.merge(m, on="subject_id", how="left", suffixes=("", "_mech"))
            if "decision_round_mech" in base.columns:
                base["decision_round"] = pd.to_numeric(base["decision_round"], errors="coerce").combine_first(
                    pd.to_numeric(base["decision_round_mech"], errors="coerce")
                )
                base = base.drop(columns=["decision_round_mech"])
            if "prior_group_mech" in base.columns:
                base["prior_group"] = base["prior_group"].combine_first(base["prior_group_mech"])
                base = base.drop(columns=["prior_group_mech"])
            if "prior_certainty_score_mech" in base.columns:
                base["prior_certainty_score"] = pd.to_numeric(base["prior_certainty_score"], errors="coerce").combine_first(
                    pd.to_numeric(base["prior_certainty_score_mech"], errors="coerce")
                )
                base = base.drop(columns=["prior_certainty_score_mech"])

        conf = _subject_confidence_metrics(run.ai_df, run.traj_df)
        if not conf.empty:
            base = base.merge(conf, on="subject_id", how="left")

        base["scenario_group"] = run.scenario_group
        base["experiment_mode"] = run.experiment_mode
        base["scenario_name"] = base["scenario_name"].fillna(run.scenario_name)
        base["feedback_mode"] = run.feedback_mode
        base["uncertainty_mode"] = run.uncertainty_mode
        base["source_folder"] = str(run.folder)
        rows.append(base)
    if not rows:
        return pd.DataFrame()
    out = pd.concat(rows, ignore_index=True)
    for c in CORE_METRICS + CONF_METRICS + ["mean_uncertainty", "mean_sigma_noise", "confidence_uncertainty_relation"]:
        if c in out.columns:
            out[c] = pd.to_numeric(out[c], errors="coerce")
    out["subject_id"] = pd.to_numeric(out["subject_id"], errors="coerce").astype("Int64")
    out = out.dropna(subset=["subject_id"]).copy()
    out["subject_id"] = out["subject_id"].astype(int)
    return out


def _load_fixed_prior_labels(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    if "subject_id" not in df.columns:
        raise ValueError("Fixed prior label CSV must contain subject_id.")
    prior_col = "prior_group_fixed" if "prior_group_fixed" in df.columns else "prior_group" if "prior_group" in df.columns else None
    if prior_col is None:
        raise ValueError("Fixed prior label CSV must contain prior_group_fixed or prior_group.")
    score_col = "prior_certainty_score_baseline" if "prior_certainty_score_baseline" in df.columns else "prior_certainty_score" if "prior_certainty_score" in df.columns else None
    out = pd.DataFrame()
    out["subject_id"] = pd.to_numeric(df["subject_id"], errors="coerce")
    out = out.dropna(subset=["subject_id"]).copy()
    out["subject_id"] = out["subject_id"].astype(int)
    out["prior_group_fixed"] = df.loc[out.index, prior_col].astype(str).str.strip().str.lower()
    if score_col is not None:
        out["prior_certainty_score_baseline"] = pd.to_numeric(df.loc[out.index, score_col], errors="coerce")
    else:
        out["prior_certainty_score_baseline"] = np.nan
    out = out[out["prior_group_fixed"].isin({"weak_prior", "strong_prior"})].copy()
    return out.drop_duplicates("subject_id", keep="last")


def _apply_fixed_prior(subject_df: pd.DataFrame, fixed_df: pd.DataFrame) -> pd.DataFrame:
    out = subject_df.copy()
    out["subject_id"] = pd.to_numeric(out["subject_id"], errors="coerce")
    out = out.dropna(subset=["subject_id"]).copy()
    out["subject_id"] = out["subject_id"].astype(int)
    out = out.merge(fixed_df, on="subject_id", how="left")
    out["prior_group_scenario"] = out.get("prior_group", np.nan)
    out["prior_certainty_score_scenario"] = out.get("prior_certainty_score", np.nan)
    return out


def _condition_completeness(run_info: pd.DataFrame) -> tuple[bool, list[str]]:
    expected = {(s, m) for s in SCENARIO_ORDER for m in MODE_ORDER}
    got = {(str(r["scenario_group"]), str(r["experiment_mode"])) for _, r in run_info.iterrows()}
    missing = sorted(list(expected - got))
    return len(missing) == 0, [f"{s} x {m}" for s, m in missing]


def _write_code_logic_audit(report_path: Path, root: Path) -> None:
    files = {
        "analysis_utils.py": root / "vis_analysis" / "analysis_utils.py",
        "run_vis_analysis.py": root / "vis_analysis" / "run_vis_analysis.py",
        "run_vis_analysis_extended.py": root / "vis_analysis" / "run_vis_analysis_extended.py",
        "run_vis_analysis_extended_backup_before_v2.py": root / "vis_analysis" / "run_vis_analysis_extended_backup_before_v2.py",
    }
    text_map: dict[str, str] = {}
    for name, path in files.items():
        try:
            text_map[name] = path.read_text(encoding="utf-8")
        except Exception:
            text_map[name] = ""

    uses_prior_group_summary = "groupby([\"scenario_group\", \"experiment_mode\", \"prior_group\"]" in text_map["analysis_utils.py"]
    base_overwrite = "out[\"prior_group\"] = out[fixed_col].fillna(out[\"prior_group\"])" in text_map["run_vis_analysis.py"]
    legacy_text = text_map.get("run_vis_analysis_extended_backup_before_v2.py", "")
    if legacy_text:
        extended_trajectory_single = "one shared representative subject" in legacy_text
    else:
        extended_trajectory_single = "one shared representative subject" in text_map["run_vis_analysis_extended.py"]
    current_text = text_map["run_vis_analysis_extended.py"]
    mode_colors_used = "MODE_COLORS = {" in current_text and "_get_color(" in current_text
    scenario_colors_used = "SCENARIO_COLORS = {" in current_text and "_get_color(" in current_text
    prior_colors_used = "PRIOR_COLORS = {" in current_text and "_get_color(" in current_text
    has_inline_colors_list = re.search(r"^\s*colors\s*=\s*\[", current_text, flags=re.MULTILINE) is not None
    has_mode_zip_literal = re.search(r"^\s*for\s+.+zip\(MODE_ORDER,\s*\[", current_text, flags=re.MULTILINE) is not None
    legacy_inline_removed = not (has_inline_colors_list or has_mode_zip_literal)

    lines = ["# Code Logic Audit", ""]
    lines.append("## 1) Prior Group Logic Consistency")
    lines.append(f"- `analysis_utils.py` summary by `prior_group`: {'FOUND' if uses_prior_group_summary else 'NOT FOUND'}.")
    lines.append(
        f"- `run_vis_analysis.py` fixed-prior overwrite back to `prior_group`: {'FOUND' if base_overwrite else 'NOT FOUND'}."
    )
    lines.append("- Action in v3: main analysis defaults to `prior_group_fixed`, while preserving scenario-specific fields.")
    lines.append("")
    lines.append("## 2) Trajectory Sampling Logic")
    lines.append(f"- Single-subject representative pattern in older extended script: {'FOUND' if extended_trajectory_single else 'NOT FOUND'}.")
    lines.append("- Action in v3: representative trajectory now supports cell-wise selection with trajectory availability checks, plus average and multi-subject robustness.")
    lines.append("")
    lines.append("## 3) Plot-Type Diversity")
    lines.append("- Action in v3: added point plots, interaction plots, distribution plots with zero-variance fallback, heatmaps, pooled+mechanism-valid scatter diagnostics, and effect-size forest plot.")
    lines.append("")
    lines.append("## 4) Statistical Tests")
    lines.append("- Action in v3: Table 1 now reports paired ratio and explicitly switches among paired/Welch/fallback test types.")
    lines.append("- Action in v3: Table 2 uses clustered SE by subject (statsmodels preferred, fallback built-in OLS sandwich).")
    lines.append("")
    lines.append("## 5) Confidence Mechanism")
    lines.append("- Action in v3: added `mean_ai_confidence`, `confidence_volatility`, `confidence_weighted_attention_pull`, `confidence_uncertainty_component`, plus uncertainty/noise summaries when available.")
    lines.append("")
    lines.append("## 6) Figure/CSV/Report Coupling")
    lines.append("- Action in v3: every generated figure writes a paired CSV and is registered in `csv/figure_index.csv`; missing-field cases are logged in `report/missing_fields.md`.")
    lines.append("")
    lines.append("## Color Mapping Consistency")
    lines.append(f"- MODE_COLORS used globally: {'YES' if mode_colors_used else 'NO'}")
    lines.append(f"- SCENARIO_COLORS used globally: {'YES' if scenario_colors_used else 'NO'}")
    lines.append(f"- PRIOR_COLORS used globally: {'YES' if prior_colors_used else 'NO'}")
    lines.append(f"- Legacy inline color lists removed: {'YES' if legacy_inline_removed else 'NO'}")
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _data_quality_report(
    report_path: Path,
    run_info: pd.DataFrame,
    warnings: list[str],
    subject_df: pd.DataFrame,
    traj_all: pd.DataFrame,
    ai_all: pd.DataFrame,
    missing_notes: list[str],
) -> tuple[bool, bool]:
    complete, missing = _condition_completeness(run_info)
    has_eight = len(run_info) == 8
    fixed_ok = "prior_group_fixed" in subject_df.columns and subject_df["prior_group_fixed"].notna().any()
    prior_50_50 = False
    if fixed_ok:
        cnt = (
            subject_df.groupby(["scenario_group", "experiment_mode", "prior_group_fixed"], dropna=False)
            .size()
            .reset_index(name="n")
        )
        piv = cnt.pivot_table(
            index=["scenario_group", "experiment_mode"],
            columns="prior_group_fixed",
            values="n",
            fill_value=0,
        )
        prior_50_50 = (
            ("weak_prior" in piv.columns)
            and ("strong_prior" in piv.columns)
            and bool(((piv["weak_prior"] == 50) & (piv["strong_prior"] == 50)).all())
        )
    else:
        cnt = pd.DataFrame()

    traj_needed = [
        "round_t",
        "subject_id",
        "P_t_h_Option_A",
        "P_t_h_Option_B",
        "P_t_h_Option_C",
        "W_t_h_health",
        "W_t_h_social",
        "W_t_h_achievement",
        "W_t_h_emotion",
        "W_t_h_resource",
        "A_t_ai_health",
        "A_t_ai_social",
        "A_t_ai_achievement",
        "A_t_ai_emotion",
        "A_t_ai_resource",
        "M_t_h_Option_A_health",
        "Q_t_ai",
    ]
    traj_missing = [c for c in traj_needed if c not in traj_all.columns]
    ai_has_q = "Q_t_ai" in ai_all.columns

    lines = ["# Data Quality Check", ""]
    lines.append(f"- Run folder count == 8: {'PASS' if has_eight else 'FAIL'} (found: {len(run_info)})")
    lines.append(f"- 8-condition completeness: {'PASS' if complete else 'FAIL'}")
    if missing:
        lines.append(f"- Missing condition(s): {', '.join(missing)}")
    lines.append("")
    lines.append("## Run Inventory")
    lines.append("```text")
    lines.append(run_info.to_string(index=False))
    lines.append("```")
    lines.append("")
    lines.append("## Subject Count Check")
    bad_subject = run_info[run_info["subjects"] != 100]
    if bad_subject.empty:
        lines.append("- PASS: each run has 100 subjects.")
    else:
        lines.append("- FAIL: some runs are not 100 subjects.")
        lines.append("```text")
        lines.append(bad_subject[["folder", "subjects"]].to_string(index=False))
        lines.append("```")
    lines.append("")
    lines.append("## Fixed Prior Check")
    lines.append(f"- `prior_group_fixed` available: {'YES' if fixed_ok else 'NO'}")
    lines.append(f"- 50/50 per scenario x mode: {'PASS' if prior_50_50 else 'FAIL'}")
    if not cnt.empty:
        lines.append("```text")
        lines.append(cnt.to_string(index=False))
        lines.append("```")
    lines.append("")
    lines.append("## File Presence / Warnings")
    if warnings:
        for w in warnings:
            lines.append(f"- {w}")
    else:
        lines.append("- No file warnings.")
    lines.append("")
    lines.append("## Trajectory / AI Field Check")
    lines.append(f"- AI logs has `Q_t_ai`: {'YES' if ai_has_q else 'NO'}")
    lines.append(f"- Missing trajectory key fields: {', '.join(traj_missing) if traj_missing else 'None'}")
    lines.append("")
    lines.append("## Missing Notes")
    if missing_notes:
        for n in missing_notes:
            lines.append(f"- {n}")
    else:
        lines.append("- None.")
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return complete and has_eight, prior_50_50


def _summary_with_metrics(df: pd.DataFrame, by: list[str], metrics: list[str]) -> pd.DataFrame:
    parts = []
    for metric in metrics:
        g = (
            df.groupby(by, dropna=False)[metric]
            .agg(["mean", "std", "median", "count"])
            .reset_index()
            .rename(
                columns={
                    "mean": f"{metric}_mean",
                    "std": f"{metric}_sd",
                    "median": f"{metric}_median",
                    "count": f"{metric}_n",
                }
            )
        )
        parts.append(g)
    if not parts:
        return pd.DataFrame(columns=by)
    out = parts[0]
    for p in parts[1:]:
        out = out.merge(p, on=by, how="outer")
    return out


def _paired_ttest(low: np.ndarray, high: np.ndarray) -> tuple[float, float, str]:
    low = np.asarray(low, dtype=float)
    high = np.asarray(high, dtype=float)
    mask = np.isfinite(low) & np.isfinite(high)
    low = low[mask]
    high = high[mask]
    if low.size < 3:
        return np.nan, np.nan, "paired_t_insufficient_n"
    if scipy_stats is not None:
        res = scipy_stats.ttest_rel(high, low, nan_policy="omit")
        return float(res.statistic), float(res.pvalue), "paired_t_scipy"
    d = high - low
    md = float(np.mean(d))
    sd = float(np.std(d, ddof=1))
    if sd <= 1e-12:
        return np.nan, np.nan, "paired_t_zero_variance"
    t = md / (sd / np.sqrt(len(d)))
    p = float(2.0 * (1.0 - 0.5 * (1.0 + math.erf(abs(t) / np.sqrt(2.0)))))
    return float(t), p, "paired_t_normal_approx"


def _indep_ttest(low: np.ndarray, high: np.ndarray) -> tuple[float, float, str]:
    low = np.asarray(low, dtype=float)
    high = np.asarray(high, dtype=float)
    low = low[np.isfinite(low)]
    high = high[np.isfinite(high)]
    if low.size < 3 or high.size < 3:
        return np.nan, np.nan, "independent_t_insufficient_n"
    if scipy_stats is not None:
        res = scipy_stats.ttest_ind(high, low, equal_var=False, nan_policy="omit")
        return float(res.statistic), float(res.pvalue), "independent_t_scipy_welch"
    ml, mh = float(np.mean(low)), float(np.mean(high))
    vl, vh = float(np.var(low, ddof=1)), float(np.var(high, ddof=1))
    se = np.sqrt(vl / len(low) + vh / len(high))
    if se <= 1e-12:
        return np.nan, np.nan, "independent_t_zero_variance"
    t = (mh - ml) / se
    p = float(2.0 * (1.0 - 0.5 * (1.0 + math.erf(abs(t) / np.sqrt(2.0)))))
    return float(t), p, "independent_t_normal_approx"


def _paired_cohens_d(low: np.ndarray, high: np.ndarray) -> float:
    low = np.asarray(low, dtype=float)
    high = np.asarray(high, dtype=float)
    mask = np.isfinite(low) & np.isfinite(high)
    d = high[mask] - low[mask]
    if d.size < 3:
        return np.nan
    sd = float(np.std(d, ddof=1))
    if sd <= 1e-12:
        return np.nan
    return float(np.mean(d) / sd)


def _independent_effect_size(low: np.ndarray, high: np.ndarray) -> float:
    low = np.asarray(low, dtype=float)
    high = np.asarray(high, dtype=float)
    low = low[np.isfinite(low)]
    high = high[np.isfinite(high)]
    if low.size < 3 or high.size < 3:
        return np.nan
    s1 = float(np.var(low, ddof=1))
    s2 = float(np.var(high, ddof=1))
    sp = np.sqrt(((low.size - 1) * s1 + (high.size - 1) * s2) / (low.size + high.size - 2))
    if sp <= 1e-12:
        return np.nan
    d = (float(np.mean(high)) - float(np.mean(low))) / sp
    # Hedges g correction
    j = 1.0 - (3.0 / (4.0 * (low.size + high.size) - 9.0))
    return float(d * j)


def _welch_df(low: np.ndarray, high: np.ndarray) -> float:
    low = np.asarray(low, dtype=float)
    high = np.asarray(high, dtype=float)
    low = low[np.isfinite(low)]
    high = high[np.isfinite(high)]
    n1, n2 = low.size, high.size
    if n1 < 2 or n2 < 2:
        return np.nan
    v1 = float(np.var(low, ddof=1))
    v2 = float(np.var(high, ddof=1))
    a = v1 / n1
    b = v2 / n2
    den = (a * a) / (n1 - 1) + (b * b) / (n2 - 1)
    if den <= 1e-12:
        return np.nan
    return float(((a + b) ** 2) / den)


def _table1_manipulation(subject_df: pd.DataFrame, out_path: Path) -> pd.DataFrame:
    human = subject_df[subject_df["experiment_mode"] == "human_only"].copy()
    indicators = ["decision_round", "preference_margin"]
    for c in ["initial_preference_margin", "preference_switching_probability", "initial_perceived_distance", "uncertainty"]:
        if c in human.columns:
            indicators.append(c)
    rows = []
    for ind in indicators:
        low = human[human["scenario_group"] == "low_conflict"][["subject_id", ind]].copy()
        high = human[human["scenario_group"] == "high_conflict"][["subject_id", ind]].copy()
        low[ind] = pd.to_numeric(low[ind], errors="coerce")
        high[ind] = pd.to_numeric(high[ind], errors="coerce")
        low_valid = low.dropna(subset=[ind]).copy()
        high_valid = high.dropna(subset=[ind]).copy()
        merged = low_valid.merge(high_valid, on="subject_id", how="inner", suffixes=("_low", "_high"))
        n_low = int(len(low_valid))
        n_high = int(len(high_valid))
        n_pairs = int(len(merged))
        paired_ratio = float(n_pairs / max(1, min(n_low, n_high)))

        low_v_all = low_valid[ind].to_numpy(dtype=float)
        high_v_all = high_valid[ind].to_numpy(dtype=float)
        low_mean = float(np.nanmean(low_v_all)) if low_v_all.size else np.nan
        low_sd = float(np.nanstd(low_v_all, ddof=1)) if low_v_all.size >= 2 else np.nan
        high_mean = float(np.nanmean(high_v_all)) if high_v_all.size else np.nan
        high_sd = float(np.nanstd(high_v_all, ddof=1)) if high_v_all.size >= 2 else np.nan

        if n_low < 3 or n_high < 3:
            test_type = "insufficient_data"
            t = np.nan
            p = np.nan
            df_stat = np.nan
            d = np.nan
            notes = "Not enough observations for reliable inferential test."
        elif paired_ratio >= 0.8 and n_pairs >= 3:
            lv = merged[f"{ind}_low"].to_numpy(dtype=float)
            hv = merged[f"{ind}_high"].to_numpy(dtype=float)
            t, p, _ = _paired_ttest(lv, hv)
            test_type = "paired_t"
            df_stat = float(max(0, n_pairs - 1))
            d = _paired_cohens_d(lv, hv)
            notes = "Paired t-test used; matched low/high subject IDs sufficiently overlap."
        else:
            lv = low_v_all
            hv = high_v_all
            t, p, tt = _indep_ttest(lv, hv)
            test_type = "welch_independent_t" if "welch" in tt or "scipy" in tt else "independent_t_fallback"
            df_stat = _welch_df(lv, hv)
            d = _independent_effect_size(lv, hv)
            notes = "Low/high conflict do not share enough matched subject IDs; Welch independent t-test used."

        rows.append(
            {
                "indicator": ind,
                "low_mean": low_mean,
                "low_sd": low_sd,
                "high_mean": high_mean,
                "high_sd": high_sd,
                "high_minus_low": high_mean - low_mean,
                "test_type": test_type,
                "n_low": n_low,
                "n_high": n_high,
                "n_pairs": n_pairs,
                "paired_subject_ratio": paired_ratio,
                "t_statistic": t,
                "df": df_stat,
                "p_value": p,
                "effect_size_d": d,
                "notes": notes,
            }
        )
    out = pd.DataFrame(rows)
    _save_csv(out, out_path)
    return out


def _regression_ready(subject_df: pd.DataFrame, out_path: Path) -> pd.DataFrame:
    df = subject_df.copy()
    df["attention_path_enabled"] = df["experiment_mode"].isin(["attention_only", "full_ai"]).astype(int)
    df["evaluation_path_enabled"] = df["experiment_mode"].isin(["evaluation_only", "full_ai"]).astype(int)
    df["high_conflict"] = (df["scenario_group"] == "high_conflict").astype(int)
    df["strong_prior_fixed"] = (df["prior_group_fixed"] == "strong_prior").astype(int)
    df["att_x_eval"] = df["attention_path_enabled"] * df["evaluation_path_enabled"]
    df["high_x_eval"] = df["high_conflict"] * df["evaluation_path_enabled"]
    df["strong_x_eval"] = df["strong_prior_fixed"] * df["evaluation_path_enabled"]
    df["high_x_strong"] = df["high_conflict"] * df["strong_prior_fixed"]
    df["high_x_strong_x_eval"] = df["high_conflict"] * df["strong_prior_fixed"] * df["evaluation_path_enabled"]
    _save_csv(df, out_path)
    return df


def _table2_regression(reg_df: pd.DataFrame, out_path: Path, note_path: Path) -> pd.DataFrame:
    predictors = [
        "attention_path_enabled",
        "evaluation_path_enabled",
        "high_conflict",
        "strong_prior_fixed",
        "att_x_eval",
        "high_x_eval",
        "strong_x_eval",
        "high_x_strong",
        "high_x_strong_x_eval",
    ]
    outcomes = ["decision_round", "preference_margin", "final_alignment_to_ai"]
    rows = []
    used_note = ""

    if sm is not None:
        used_note = "statsmodels OLS with cluster(subject_id) robust SE."
        for y in outcomes:
            d = reg_df.copy()
            if y == "final_alignment_to_ai":
                d = d[d["experiment_mode"] != "human_only"].copy()
            cols = [y, "subject_id"] + predictors
            for c in cols:
                d[c] = pd.to_numeric(d[c], errors="coerce")
            d = d.dropna(subset=cols).copy()
            if d.empty:
                continue
            x = sm.add_constant(d[predictors], has_constant="add")
            model = sm.OLS(d[y], x).fit(cov_type="cluster", cov_kwds={"groups": d["subject_id"]})
            local_note = used_note
            if np.asarray(model.bse).dtype.kind in {"f", "i"} and np.isnan(np.asarray(model.bse, dtype=float)).any():
                model = sm.OLS(d[y], x).fit(cov_type="HC1")
                local_note = "statsmodels OLS with HC1 robust SE fallback (cluster SE singular)."
            for term in x.columns:
                rows.append(
                    {
                        "outcome": y,
                        "term": term,
                        "coef": float(model.params.get(term, np.nan)),
                        "std_err": float(model.bse.get(term, np.nan)),
                        "t_value": float(model.tvalues.get(term, np.nan)),
                        "p_value": float(model.pvalues.get(term, np.nan)),
                        "n_obs": int(model.nobs),
                        "n_subjects": int(d["subject_id"].nunique()),
                        "r_squared": float(model.rsquared),
                        "model_note": local_note,
                    }
                )
    else:
        used_note = "Built-in OLS with cluster sandwich fallback (statsmodels unavailable)."
        for y in outcomes:
            d = reg_df.copy()
            if y == "final_alignment_to_ai":
                d = d[d["experiment_mode"] != "human_only"].copy()
            cols = [y, "subject_id"] + predictors
            for c in cols:
                d[c] = pd.to_numeric(d[c], errors="coerce")
            d = d.dropna(subset=cols).copy()
            if d.empty:
                continue
            yv = d[y].to_numpy(dtype=float)
            xv = d[predictors].to_numpy(dtype=float)
            xv = np.column_stack([np.ones(len(xv)), xv])
            names = ["const"] + predictors
            cl = d["subject_id"].astype(str).to_numpy()
            xtx_inv = np.linalg.pinv(xv.T @ xv)
            beta = xtx_inv @ (xv.T @ yv)
            resid = yv - xv @ beta
            unique = np.unique(cl)
            meat = np.zeros((xv.shape[1], xv.shape[1]), dtype=float)
            for gid in unique:
                idx = np.where(cl == gid)[0]
                xg = xv[idx, :]
                ug = resid[idx].reshape(-1, 1)
                xugu = xg.T @ ug
                meat += xugu @ xugu.T
            n = xv.shape[0]
            k = xv.shape[1]
            g = len(unique)
            corr = (g / (g - 1.0)) * ((n - 1.0) / (n - k)) if g > 1 and n > k else 1.0
            vcov = corr * (xtx_inv @ meat @ xtx_inv)
            se = np.sqrt(np.clip(np.diag(vcov), 0.0, np.inf))
            tvals = np.divide(beta, se, out=np.full_like(beta, np.nan), where=se > 1e-12)
            pvals = 2.0 * (1.0 - 0.5 * (1.0 + np.vectorize(math.erf)(np.abs(tvals) / np.sqrt(2.0))))
            ybar = float(np.mean(yv))
            sst = float(np.sum((yv - ybar) ** 2))
            ssr = float(np.sum((yv - xv @ beta) ** 2))
            r2 = 1.0 - ssr / sst if sst > 1e-12 else np.nan
            for i, term in enumerate(names):
                rows.append(
                    {
                        "outcome": y,
                        "term": term,
                        "coef": float(beta[i]),
                        "std_err": float(se[i]),
                        "t_value": float(tvals[i]),
                        "p_value": float(pvals[i]),
                        "n_obs": int(n),
                        "n_subjects": int(d["subject_id"].nunique()),
                        "r_squared": float(r2),
                        "model_note": used_note,
                    }
                )
    out = pd.DataFrame(rows)
    _save_csv(out, out_path)
    note_path.write_text(used_note + "\n", encoding="utf-8")
    return out


def _table3_alignment(subject_df: pd.DataFrame, out_path: Path) -> pd.DataFrame:
    d = subject_df[subject_df["experiment_mode"] != "human_only"].copy()
    d["final_alignment_to_ai"] = pd.to_numeric(d["final_alignment_to_ai"], errors="coerce")
    d = d.dropna(subset=["final_alignment_to_ai"]).copy()
    g = (
        d.groupby(["scenario_group", "experiment_mode"], dropna=False)["final_alignment_to_ai"]
        .agg(["mean", "std", "count"])
        .reset_index()
        .rename(columns={"std": "sd", "count": "n"})
    )
    g["se"] = g["sd"] / np.sqrt(g["n"].clip(lower=1))
    g["ci_low"] = g["mean"] - 1.96 * g["se"]
    g["ci_high"] = g["mean"] + 1.96 * g["se"]
    _save_csv(g, out_path)
    return g


def _table4_prior(subject_df: pd.DataFrame, out_path: Path) -> pd.DataFrame:
    g = (
        subject_df.groupby(["scenario_group", "experiment_mode", "prior_group_fixed"], dropna=False)
        .size()
        .reset_index(name="n")
    )
    _save_csv(g, out_path)
    return g


def _figure4_alt_matrix(subject_df: pd.DataFrame, dirs: dict[str, Path], fig_idx: list[dict[str, Any]]) -> None:
    metrics = ["attention_shift", "evaluation_revision"]
    out = pd.concat(
        [_agg_with_ci(subject_df, ["experiment_mode", "scenario_group"], metric) for metric in metrics],
        ignore_index=True,
    )
    csv_path = dirs["csv"] / "fig4_alt_mechanism_matrix_data.csv"
    _save_csv(out, csv_path)
    finite = out[["mean", "ci_low", "ci_high"]].apply(pd.to_numeric, errors="coerce").stack().dropna()
    vmax = max(0.7, float(finite.max())) if not finite.empty else 1.0
    if vmax <= 1e-12:
        vmax = 1.0
    norm = Normalize(vmin=0.0, vmax=vmax)
    cmap = plt.get_cmap("YlGnBu").copy()
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 5.0), sharey=True)
    for ax, scenario, panel in zip(axes, SCENARIO_ORDER, ["Panel A", "Panel B"]):
        ds = out[out["scenario_group"] == scenario].copy()
        for i, mode in enumerate(MODE_ORDER):
            ax.axhspan(i - 0.5, i + 0.5, color="#F5F2EA" if i % 2 == 0 else "#FFFFFF", zorder=0)
            for j, metric in enumerate(metrics):
                row = ds[(ds["experiment_mode"] == mode) & (ds["metric"] == metric)]
                if row.empty:
                    continue
                mean = float(row["mean"].iloc[0])
                ci_width = float(row["ci_high"].iloc[0] - row["ci_low"].iloc[0])
                size = 210 + 680 * min(max(mean, 0.0) / vmax, 1.0)
                ring = size + 220 * min(ci_width / max(vmax, 1e-12), 1.0)
                ax.scatter(j, i, s=ring, facecolors="none", edgecolors="#2D2D2D", linewidths=0.8, alpha=0.45, zorder=2)
                ax.scatter(j, i, s=size, color=cmap(norm(mean)), edgecolor="white", linewidth=0.75, zorder=3)
                ax.text(j + 0.18, i, f"{mean:.2f}", ha="left", va="center", fontsize=10, color="#202020", zorder=4)
        ax.set_xticks(range(len(metrics)))
        ax.set_xticklabels([_pretty_label(m) for m in metrics])
        ax.set_yticks(range(len(MODE_ORDER)))
        ax.set_yticklabels([_short_label(m, "mode") for m in MODE_ORDER])
        ax.set_xlim(-0.55, len(metrics) - 0.20)
        ax.set_ylim(len(MODE_ORDER) - 0.5, -0.5)
        _alt_panel_label(ax, panel, f"{_short_label(scenario, 'scenario')} Path Activation")
        _style_alt_ax(ax, grid_axis="none")
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=axes.ravel().tolist(), fraction=0.035, pad=0.02, label="Mean")
    png, pdf = _save_fig(fig, dirs["fig_main"] / "fig4_alt_mechanism_matrix")
    _register_fig(fig_idx, "Figure4_alt_matrix", "Path Activation Bubble Matrix", "main_text", "Path activation matrix with mean encoded by color and CI width by ring size", png, pdf, csv_path)


def _figure5_alt_dumbbell(subject_df: pd.DataFrame, dirs: dict[str, Path], fig_idx: list[dict[str, Any]]) -> None:
    metrics = ["decision_round", "preference_margin"]
    out = pd.concat(
        [_agg_with_ci(subject_df, ["experiment_mode", "scenario_group"], metric) for metric in metrics],
        ignore_index=True,
    )
    csv_path = dirs["csv"] / "fig5_alt_dumbbell_data.csv"
    _save_csv(out, csv_path)
    fig, axes = plt.subplots(2, 2, figsize=(11.6, 7.8), sharex=True, sharey=False)
    for r, scenario in enumerate(SCENARIO_ORDER):
        for c, metric in enumerate(metrics):
            ax = axes[r, c]
            ds_sum = out[(out["scenario_group"] == scenario) & (out["metric"] == metric)].copy()
            ax.axhline(0, color="#D9D2C5", linewidth=0.7, zorder=0)
            for i, mode in enumerate(MODE_ORDER):
                vals = pd.to_numeric(
                    subject_df.loc[
                        (subject_df["scenario_group"] == scenario) & (subject_df["experiment_mode"] == mode),
                        metric,
                    ],
                    errors="coerce",
                ).dropna()
                if vals.empty:
                    continue
                color = _alt_color(mode, "mode")
                arr = vals.to_numpy(dtype=float)
                if arr.size >= 2 and float(np.var(arr, ddof=1)) > 1e-12:
                    violin = ax.violinplot([arr], positions=[i], widths=0.72, showmeans=False, showextrema=False)
                    for body in violin.get("bodies", []):
                        body.set_facecolor(color)
                        body.set_edgecolor("none")
                        body.set_alpha(0.18)
                jitter = (((np.arange(arr.size) * 37) % 101) / 100.0 - 0.5) * 0.28
                ax.scatter(np.full(arr.size, i) + jitter, arr, s=8, color=color, alpha=0.22, linewidth=0, zorder=2)
                bp = ax.boxplot(
                    [arr],
                    positions=[i],
                    widths=0.28,
                    patch_artist=True,
                    showfliers=False,
                    medianprops={"color": "#2A2A2A", "linewidth": 1.0},
                    boxprops={"facecolor": "#FFFFFF", "edgecolor": color, "linewidth": 1.0},
                    whiskerprops={"color": color, "linewidth": 0.9},
                    capprops={"color": color, "linewidth": 0.9},
                )
                for patch in bp.get("boxes", []):
                    patch.set_alpha(0.82)
                row = ds_sum[ds_sum["experiment_mode"] == mode]
                if not row.empty:
                    mean = float(row["mean"].iloc[0])
                    low = float(row["ci_low"].iloc[0])
                    high = float(row["ci_high"].iloc[0])
                    ax.errorbar(
                        i,
                        mean,
                        yerr=[[mean - low], [high - mean]],
                        fmt="o",
                        color="#1F1F1F",
                        ecolor="#1F1F1F",
                        elinewidth=1.0,
                        capsize=2.5,
                        markersize=4,
                        zorder=4,
                    )
            ax.set_xticks(range(len(MODE_ORDER)))
            ax.set_xticklabels([_short_label(m, "mode") for m in MODE_ORDER])
            ax.set_ylabel(_pretty_label(metric))
            _alt_panel_label(ax, f"Panel {chr(65 + r * len(metrics) + c)}", f"{_short_label(scenario, 'scenario')} | {_pretty_label(metric)}")
            _style_alt_ax(ax, grid_axis="y")
    png, pdf = _save_fig(fig, dirs["fig_main"] / "fig5_alt_conflict_dumbbell")
    _register_fig(fig_idx, "Figure5_alt_dumbbell", "Outcome Raincloud Cards", "main_text", "Subject-level distribution cards with box summaries and mean CIs", png, pdf, csv_path)


def _figure7_alt_slope(subject_df: pd.DataFrame, dirs: dict[str, Path], fig_idx: list[dict[str, Any]]) -> None:
    metrics = ["attention_shift", "evaluation_revision", "decision_round", "preference_margin"]
    out = pd.concat(
        [_agg_with_ci(subject_df, ["scenario_group", "experiment_mode"], metric) for metric in metrics],
        ignore_index=True,
    )
    csv_path = dirs["csv"] / "fig7_alt_slope_data.csv"
    _save_csv(out, csv_path)
    fig, axes = plt.subplots(2, 2, figsize=(11.6, 7.4), sharex=True, sharey=True)
    for ax, metric, panel in zip(axes.flatten(), metrics, ["Panel A", "Panel B", "Panel C", "Panel D"]):
        ds = out[out["metric"] == metric].copy()
        finite = ds[["mean", "ci_low", "ci_high"]].apply(pd.to_numeric, errors="coerce").stack().dropna()
        lo = float(finite.min()) if not finite.empty else 0.0
        hi = float(finite.max()) if not finite.empty else 1.0
        if abs(hi - lo) <= 1e-12:
            hi = lo + 1.0
        norm = Normalize(vmin=lo, vmax=hi)
        cmap = plt.get_cmap("YlGnBu").copy()
        for i, scenario in enumerate(SCENARIO_ORDER):
            ax.axhspan(i - 0.5, i + 0.5, color="#F5F2EA" if i % 2 == 0 else "#FFFFFF", zorder=0)
            for j, mode in enumerate(MODE_ORDER):
                row = ds[(ds["scenario_group"] == scenario) & (ds["experiment_mode"] == mode)]
                if row.empty:
                    continue
                mean = float(row["mean"].iloc[0])
                low = float(row["ci_low"].iloc[0])
                high = float(row["ci_high"].iloc[0])
                ci_width = high - low
                size = 160 + 560 * float(norm(mean))
                ring = size + 145 * min(ci_width / max(hi - lo, 1e-12), 1.0)
                ax.scatter(j, i, s=ring, facecolors="none", edgecolors="#4A4640", linewidths=0.7, alpha=0.42, zorder=2)
                ax.scatter(j, i, s=size, color=cmap(norm(mean)), edgecolor="white", linewidth=0.75, zorder=3)
                text_color = "#1F1F1F"
                ax.text(j, i, f"{mean:.2f}", ha="center", va="center", fontsize=10, color=text_color, zorder=4)
        ax.set_yticks(range(len(SCENARIO_ORDER)))
        ax.set_yticklabels([_short_label(s, "scenario") for s in SCENARIO_ORDER])
        ax.set_xticks(range(len(MODE_ORDER)))
        ax.set_xticklabels([_short_label(m, "mode") for m in MODE_ORDER])
        ax.set_xlim(-0.55, len(MODE_ORDER) - 0.45)
        ax.set_ylim(len(SCENARIO_ORDER) - 0.5, -0.5)
        _alt_panel_label(ax, panel, _pretty_label(metric))
        _style_alt_ax(ax, grid_axis="none")
        for spine in ax.spines.values():
            spine.set_visible(False)
    png, pdf = _save_fig(fig, dirs["fig_mod"] / "fig7_alt_conflict_slope")
    _register_fig(fig_idx, "Figure7_alt_slope", "Conflict Moderation Dot Matrix", "moderation", "Scenario-by-mode value matrix for conflict moderation metrics", png, pdf, csv_path)


def _figure8_alt_radar(out: pd.DataFrame, dirs: dict[str, Path], fig_idx: list[dict[str, Any]]) -> None:
    metrics = ["decision_round", "preference_margin", "final_alignment_to_ai"]
    base = out[out["metric"].isin(metrics)].copy()
    if base.empty:
        return
    paths = ["attention_only", "evaluation_only", "full_ai"]
    data = base[
        base["experiment_mode"].isin(paths) & base["prior_group_fixed"].isin(PRIOR_ORDER)
    ].copy()
    if data.empty:
        return
    csv_path = dirs["csv"] / "fig8_alt_prior_radar_data.csv"
    _save_csv(data, csv_path)
    fig, axes = plt.subplots(2, 3, figsize=(14.4, 8.4), sharex=False, sharey=True)
    for r, scenario in enumerate(SCENARIO_ORDER):
        for c, metric in enumerate(metrics):
            ax = axes[r, c]
            ds = data[(data["scenario_group"] == scenario) & (data["metric"] == metric)].copy()
            finite = ds[["mean", "ci_low", "ci_high"]].apply(pd.to_numeric, errors="coerce").stack().dropna()
            xmin = float(finite.min()) if not finite.empty else 0.0
            xmax = float(finite.max()) if not finite.empty else 1.0
            span = max(xmax - xmin, 1e-9)
            xmin -= 0.12 * span
            xmax += 0.16 * span
            for i, mode in enumerate(paths):
                weak = ds[(ds["experiment_mode"] == mode) & (ds["prior_group_fixed"] == "weak_prior")]
                strong = ds[(ds["experiment_mode"] == mode) & (ds["prior_group_fixed"] == "strong_prior")]
                if weak.empty or strong.empty:
                    continue
                yy = i
                color = _alt_color(mode, "mode")
                wmean = float(weak["mean"].iloc[0])
                smean = float(strong["mean"].iloc[0])
                wlow = float(weak["ci_low"].iloc[0])
                whigh = float(weak["ci_high"].iloc[0])
                slow = float(strong["ci_low"].iloc[0])
                shigh = float(strong["ci_high"].iloc[0])
                ax.plot([wmean, smean], [yy, yy], color=color, linewidth=7.0, solid_capstyle="round", alpha=0.20, zorder=1)
                ax.errorbar(
                    wmean,
                    yy - 0.07,
                    xerr=[[wmean - wlow], [whigh - wmean]],
                    fmt="o",
                    color=_alt_color("weak_prior", "prior"),
                    ecolor=_alt_color("weak_prior", "prior"),
                    elinewidth=0.9,
                    capsize=2.0,
                    markersize=5.2,
                    markeredgecolor="white",
                    markeredgewidth=0.7,
                    zorder=3,
                    label="WP" if (r == 0 and c == 0 and i == 0) else "",
                )
                ax.errorbar(
                    smean,
                    yy + 0.07,
                    xerr=[[smean - slow], [shigh - smean]],
                    fmt="o",
                    color=_alt_color("strong_prior", "prior"),
                    ecolor=_alt_color("strong_prior", "prior"),
                    elinewidth=0.9,
                    capsize=2.0,
                    markersize=5.2,
                    markeredgecolor="white",
                    markeredgewidth=0.7,
                    zorder=3,
                    label="SP" if (r == 0 and c == 0 and i == 0) else "",
                )
                delta = wmean - smean
                ax.text(xmax, yy, f"螖 {delta:.2f}", ha="right", va="center", fontsize=9, color="#5E5A52")
            ax.set_yticks(np.arange(len(paths)))
            ax.set_yticklabels([_short_label(p, "mode") for p in paths])
            ax.invert_yaxis()
            ax.set_xlim(xmin, xmax)
            ax.set_xlabel(_pretty_label(metric))
            _alt_panel_label(ax, f"Panel {chr(65 + r * len(metrics) + c)}", f"{_short_label(scenario, 'scenario')} | {_pretty_label(metric)}")
            _style_alt_ax(ax, grid_axis="x")
            ax.text(0.98, -0.25, "螖 = weak - strong", transform=ax.transAxes, ha="right", va="top", fontsize=9, color="#6A655D")
    fig.subplots_adjust(hspace=0.42, wspace=0.25)
    axes[0, 0].legend(title="Prior", fontsize=10, frameon=False, loc="lower right")
    png, pdf = _save_fig(fig, dirs["fig_mod"] / "fig8_alt_prior_radar")
    _register_fig(fig_idx, "Figure8_alt_radar", "Prior Paired Dumbbell Matrix", "moderation", "Weak-strong paired prior comparison by AI path, outcome, and scenario", png, pdf, csv_path)


def _figure9_alt_bubble(subject_df: pd.DataFrame, dirs: dict[str, Path], fig_idx: list[dict[str, Any]]) -> None:
    need = ["mean_ai_confidence", "confidence_weighted_attention_pull", "confidence_uncertainty_component"]
    if any(c not in subject_df.columns for c in need):
        return
    metrics = ["mean_ai_confidence", "confidence_weighted_attention_pull", "confidence_uncertainty_component"]
    if "confidence_volatility" in subject_df.columns:
        metrics.append("confidence_volatility")
    parts = []
    for metric in metrics:
        d = subject_df[subject_df["experiment_mode"] != "human_only"].copy()
        if metric == "confidence_weighted_attention_pull":
            d = d[d["experiment_mode"].isin(["attention_only", "full_ai"])].copy()
        parts.append(_agg_with_ci(d, ["experiment_mode", "scenario_group"], metric))
    g = pd.concat(parts, ignore_index=True)
    csv_path = dirs["csv"] / "fig9_alt_confidence_bubble_data.csv"
    _save_csv(g, csv_path)
    plot_modes = MODE_ORDER[1:]
    fig, ax = plt.subplots(figsize=(9.6, 6.4))
    y_order = metrics
    offsets = {"low_conflict": -0.14, "high_conflict": 0.14}
    for i, metric in enumerate(y_order):
        dm_metric = g[g["metric"] == metric].copy()
        finite = dm_metric[["mean", "ci_low", "ci_high"]].apply(pd.to_numeric, errors="coerce").stack().dropna()
        hi = max(float(finite.max()), 1e-12) if not finite.empty else 1.0
        ax.axhspan(i - 0.5, i + 0.5, color="#F4F1EA" if i % 2 == 0 else "#FFFFFF", zorder=0)
        for j, mode in enumerate(plot_modes):
            cell_left = j - 0.36
            for scenario in SCENARIO_ORDER:
                row = g[(g["metric"] == metric) & (g["experiment_mode"] == mode) & (g["scenario_group"] == scenario)]
                if row.empty:
                    continue
                mean = float(row["mean"].iloc[0])
                low = float(row["ci_low"].iloc[0])
                high = float(row["ci_high"].iloc[0])
                yy = i + offsets[scenario]
                color = _alt_color(scenario, "scenario")
                width = 0.70 * min(max(mean / hi, 0.0), 1.0)
                low_x = cell_left + 0.70 * min(max(low / hi, 0.0), 1.0)
                high_x = cell_left + 0.70 * min(max(high / hi, 0.0), 1.0)
                end_x = cell_left + width
                ax.plot([cell_left, end_x], [yy, yy], color=color, linewidth=5.8, solid_capstyle="round", alpha=0.74, zorder=2)
                ax.plot([low_x, high_x], [yy, yy], color="#2D2D2D", linewidth=0.8, alpha=0.55, zorder=3)
                ax.scatter(end_x, yy, s=24, color=color, edgecolor="white", linewidth=0.6, zorder=4)
                ax.text(j + 0.42, yy, f"{mean:.2f}", ha="right", va="center", fontsize=9, color="#2A2A2A")
            ax.vlines([j - 0.42, j + 0.42], i - 0.42, i + 0.42, color="#E1DCD0", linewidth=0.6, zorder=1)
    ax.set_xticks(range(len(plot_modes)))
    ax.set_xticklabels([_short_label(m, "mode") for m in plot_modes])
    ax.set_yticks(range(len(y_order)))
    ax.set_yticklabels([_pretty_label(m) for m in y_order])
    ax.set_xlim(-0.55, len(plot_modes) - 0.45)
    ax.set_ylim(len(y_order) - 0.5, -0.5)
    _alt_panel_label(ax, "Panel A", "Confidence Gate Diagnostic Matrix", text_fontsize=12, text_fontweight="bold")
    _style_alt_ax(ax, grid_axis="none")
    for spine in ax.spines.values():
        spine.set_visible(False)
    handles = [
        plt.Line2D([0], [0], marker="o", linestyle="", color=_alt_color(s, "scenario"), markerfacecolor="none", label=_short_label(s, "scenario"))
        for s in SCENARIO_ORDER
    ]
    ax.legend(
        handles=handles,
        title="Scenario",
        fontsize=10,
        frameon=False,
        loc="upper left",
        bbox_to_anchor=(1.02, 1.0),
        borderaxespad=0.0,
    )
    png, pdf = _save_fig(fig, dirs["fig_conf"] / "fig9_alt_confidence_bubble")
    _register_fig(fig_idx, "Figure9_alt_bubble", "Confidence Gate Microbar Matrix", "confidence", "Metric-by-mode confidence diagnostic matrix with within-row microbars and CI markers", png, pdf, csv_path)


def _figure6c_alt_heatmap(g2: pd.DataFrame, dirs: dict[str, Path], fig_idx: list[dict[str, Any]]) -> None:
    data = g2.copy()
    csv_path = dirs["csv"] / "fig6C_alt_margin_heatmap_data.csv"
    _save_csv(data, csv_path)
    x_cap = 200.0
    fig, axes = plt.subplots(2, 2, figsize=(14, 9), sharex=True, sharey=True)
    for ax, (s, p) in zip(axes.flatten(), [(s, p) for s in SCENARIO_ORDER for p in PRIOR_ORDER]):
        ds = data[(data["scenario_group"] == s) & (data["prior_group_fixed"] == p)]
        for m in MODE_ORDER:
            dm = ds[ds["experiment_mode"] == m].sort_values("round_t")
            if dm.empty:
                continue
            x = pd.to_numeric(dm["round_t"], errors="coerce").to_numpy(dtype=float)
            y = pd.to_numeric(dm["mean"], errors="coerce").to_numpy(dtype=float)
            low = pd.to_numeric(dm["ci_low"], errors="coerce").to_numpy(dtype=float)
            high = pd.to_numeric(dm["ci_high"], errors="coerce").to_numpy(dtype=float)
            color = _alt_color(m, "mode")
            is_key = m in {"evaluation_only", "full_ai"}
            ax.plot(x, y, color=color, linewidth=2.2 if is_key else 1.1, alpha=0.98 if is_key else 0.36, label=_short_label(m, "mode"), zorder=3 if is_key else 2)
            band_scale = 0.42
            low_vis = y - (y - low) * band_scale
            high_vis = y + (high - y) * band_scale
            ax.fill_between(x, low_vis, high_vis, color=color, alpha=0.10 if is_key else 0.035, linewidth=0, zorder=1)
        ax.set_title(f"{_short_label(s, 'scenario')} | {_short_label(p, 'prior')}")
        _label_metric_axis(ax, "round_t", "experiment_mode")
        ax.set_ylabel("Margin_T")
        ax.set_xlim(0, x_cap)
        ax.set_ylim(0, 1.0)
        _style_alt_ax(ax, grid_axis="y")
    axes[0, 0].legend(title="Mode", fontsize=10, frameon=False)
    png, pdf = _save_fig(fig, dirs["fig_traj"] / "fig6C_alt_margin_heatmap")
    _register_fig(fig_idx, "Figure6C_alt_heatmap", "Margin Trajectory With CI", "trajectories", "Mean preference margin trajectory with uncertainty bands", png, pdf, csv_path)


def _figure6d_alt_threshold_heatmap(tt: pd.DataFrame, threshold: float, dirs: dict[str, Path], fig_idx: list[dict[str, Any]]) -> None:
    work = tt[["scenario_group", "experiment_mode", "prior_group_fixed", "subject_id", "round_t", "max_preference_current"]].copy()
    work["round_t"] = pd.to_numeric(work["round_t"], errors="coerce")
    work["max_preference_current"] = pd.to_numeric(work["max_preference_current"], errors="coerce")
    max_round = int(work["round_t"].max()) if work["round_t"].notna().any() else 0
    x_cap = min(200, max_round) if max_round > 0 else 200
    data = (
        work.groupby(["scenario_group", "experiment_mode", "prior_group_fixed", "round_t"], dropna=False)["max_preference_current"]
        .agg(["mean", "std", "count"])
        .reset_index()
        .rename(columns={"std": "sd", "count": "n"})
    )
    data["se"] = data["sd"] / np.sqrt(data["n"].clip(lower=1))
    data["ci_low"] = data["mean"] - 1.96 * data["se"]
    data["ci_high"] = data["mean"] + 1.96 * data["se"]
    data["metric"] = "max_preference_current"
    csv_path = dirs["csv"] / "fig6D_alt_threshold_gap_heatmap_data.csv"
    _save_csv(data, csv_path)
    fig, axes = plt.subplots(2, 2, figsize=(14, 9), sharex=True, sharey=True)
    for ax, (s, p) in zip(axes.flatten(), [(s, p) for s in SCENARIO_ORDER for p in PRIOR_ORDER]):
        ds = data[(data["scenario_group"] == s) & (data["prior_group_fixed"] == p)]
        for i, mode in enumerate(MODE_ORDER):
            dm = ds[ds["experiment_mode"] == mode].sort_values("round_t")
            if dm.empty:
                continue
            x = pd.to_numeric(dm["round_t"], errors="coerce").to_numpy(dtype=float)
            y = pd.to_numeric(dm["mean"], errors="coerce").to_numpy(dtype=float)
            low = pd.to_numeric(dm["ci_low"], errors="coerce").to_numpy(dtype=float)
            high = pd.to_numeric(dm["ci_high"], errors="coerce").to_numpy(dtype=float)
            color = _alt_color(mode, "mode")
            is_key = mode in {"evaluation_only", "full_ai"}
            ax.plot(x, y, color=color, linewidth=2.2 if is_key else 1.1, alpha=0.98 if is_key else 0.36, label=_short_label(mode, "mode"), zorder=3 if is_key else 2)
            band_scale = 0.42
            low_vis = y - (y - low) * band_scale
            high_vis = y + (high - y) * band_scale
            ax.fill_between(x, low_vis, high_vis, color=color, alpha=0.10 if is_key else 0.035, linewidth=0, zorder=1)
        ax.axhline(float(threshold), color="#6A655D", linestyle="--", linewidth=0.9, alpha=0.65)
        ax.set_xlim(0, x_cap)
        ax.set_xticks(np.arange(0, x_cap + 1, 40))
        ax.set_ylim(0, 1.0)
        ax.set_title(f"{_short_label(s, 'scenario')} | {_short_label(p, 'prior')}")
        _label_metric_axis(ax, "round_t", "max_preference_current")
        ax.set_ylabel("Max_Preference_Current")
        _style_alt_ax(ax, grid_axis="y")
    axes[0, 0].legend(title="Mode", fontsize=10, frameon=False)
    png, pdf = _save_fig(fig, dirs["fig_traj"] / "fig6D_alt_threshold_gap_heatmap")
    _register_fig(fig_idx, "Figure6D_alt_heatmap", "Threshold Trajectory With CI", "trajectories", "Mean maximum-preference trajectory with threshold line and uncertainty bands", png, pdf, csv_path)


def _figure4(subject_df: pd.DataFrame, dirs: dict[str, Path], fig_idx: list[dict[str, Any]]) -> None:
    panels = []
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, metric, title in zip(
        axes,
        ["attention_shift", "evaluation_revision"],
        ["Panel A. Attention Shift", "Panel B. Evaluation Revision"],
    ):
        s = _agg_with_ci(subject_df, ["experiment_mode", "scenario_group"], metric)
        _point_with_ci(
            ax,
            s,
            "experiment_mode",
            "scenario_group",
            metric,
            title,
            metric,
            MODE_ORDER,
            SCENARIO_ORDER,
        )
        panels.append(s)
    axes[1].legend(title="SC")
    png, pdf = _save_fig(fig, dirs["fig_main"] / "fig4_mechanism_isolation_point")

    fig2, axes2 = plt.subplots(1, 2, figsize=(13, 5))
    for ax, metric, title in zip(
        axes2,
        ["attention_shift", "evaluation_revision"],
        ["Panel A. Attention Shift", "Panel B. Evaluation Revision"],
    ):
        s = _agg_with_ci(subject_df, ["experiment_mode", "scenario_group"], metric)
        _bar_with_ci(
            ax,
            s,
            "experiment_mode",
            "scenario_group",
            title,
            metric,
            MODE_ORDER,
            SCENARIO_ORDER,
        )
    axes2[1].legend(title="SC")
    apng, apdf = _save_fig(fig2, dirs["fig_appendix"] / "fig4_mechanism_isolation_bar")

    data = pd.concat(panels, ignore_index=True)
    _save_csv(data, dirs["csv"] / "fig4_mechanism_isolation_data.csv")
    fig_idx.append(
        {
            "figure_id": "Figure4A",
            "title": "Mechanism Isolation Point",
            "placement": "main_text",
            "theoretical_question": "Pathway isolation validity",
            "png": str(png),
            "pdf": str(pdf),
            "csv": str(dirs["csv"] / "fig4_mechanism_isolation_data.csv"),
            "status": "generated",
        }
    )
    fig_idx.append(
        {
            "figure_id": "Figure4B",
            "title": "Mechanism Isolation Bar",
            "placement": "appendix",
            "theoretical_question": "Bar-style robustness view",
            "png": str(apng),
            "pdf": str(apdf),
            "csv": str(dirs["csv"] / "fig4_mechanism_isolation_data.csv"),
            "status": "generated",
        }
    )
    _figure4_alt_matrix(subject_df, dirs, fig_idx)


def _figure5(subject_df: pd.DataFrame, dirs: dict[str, Path], fig_idx: list[dict[str, Any]]) -> None:
    stats_parts = []
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, metric, title in zip(
        axes,
        ["decision_round", "preference_margin"],
        ["Panel A. Decision Round", "Panel B. Preference Margin"],
    ):
        s = _agg_with_ci(subject_df, ["experiment_mode", "scenario_group"], metric)
        _point_with_ci(
            ax,
            s,
            "experiment_mode",
            "scenario_group",
            metric,
            title,
            metric,
            MODE_ORDER,
            SCENARIO_ORDER,
        )
        stats_parts.append(s)
    axes[1].legend(title="SC")
    png, pdf = _save_fig(fig, dirs["fig_main"] / "fig5_judgment_outcomes_point")

    fig2, axes2 = plt.subplots(1, 2, figsize=(14, 5))
    rng = np.random.default_rng(42)
    for ax, metric, title in zip(
        axes2,
        ["decision_round", "preference_margin"],
        ["Panel A. Decision Round Distribution", "Panel B. Preference Margin Distribution"],
    ):
        d = subject_df[["experiment_mode", "scenario_group", metric]].copy()
        d[metric] = pd.to_numeric(d[metric], errors="coerce")
        d = d.dropna(subset=[metric]).copy()
        groups = [d[d["experiment_mode"] == m][metric].to_numpy(dtype=float) for m in MODE_ORDER if not d[d["experiment_mode"] == m].empty]
        labels = [m for m in MODE_ORDER if not d[d["experiment_mode"] == m].empty]
        if groups:
            positions = list(np.arange(1, len(groups) + 1))
            _safe_violinplot(
                ax=ax,
                groups=groups,
                positions=positions,
                labels=labels,
                palette_type="mode",
                context="Figure5B",
                metric=metric,
            )
            ax.boxplot(groups, positions=positions, widths=0.2, showfliers=False)
            for i, m in enumerate(labels):
                vals = d[d["experiment_mode"] == m][metric].to_numpy(dtype=float)
                jitter = rng.normal(0, 0.05, size=len(vals))
                ax.scatter(np.full(len(vals), i + 1) + jitter, vals, s=10, alpha=0.25, color=_get_color(m, "mode"))
            ax.set_xticks(np.arange(1, len(labels) + 1))
            ax.set_xticklabels([_short_label(m, "mode") for m in labels], rotation=0, ha="center")
        ax.set_title(_pretty_panel_title(title))
        ax.set_ylabel(_pretty_label(metric))
        ax.grid(axis="y", linestyle="--", alpha=0.2)
    apng, apdf = _save_fig(fig2, dirs["fig_appendix"] / "fig5_judgment_outcomes_distribution")

    _save_csv(pd.concat(stats_parts, ignore_index=True), dirs["csv"] / "fig5_judgment_outcomes_data.csv")
    fig_idx.append(
        {
            "figure_id": "Figure5A",
            "title": "Judgment Outcomes Point",
            "placement": "main_text",
            "theoretical_question": "Which pathway drives convergence and clarity?",
            "png": str(png),
            "pdf": str(pdf),
            "csv": str(dirs["csv"] / "fig5_judgment_outcomes_data.csv"),
            "status": "generated",
        }
    )
    fig_idx.append(
        {
            "figure_id": "Figure5B",
            "title": "Judgment Outcomes Distribution",
            "placement": "appendix",
            "theoretical_question": "Subject-level distribution robustness",
            "png": str(apng),
            "pdf": str(apdf),
            "csv": str(dirs["csv"] / "fig5_judgment_outcomes_data.csv"),
            "status": "generated",
        }
    )
    _figure5_alt_dumbbell(subject_df, dirs, fig_idx)


def _prepare_traj_all(runs: list[RunData]) -> pd.DataFrame:
    rows = []
    for run in runs:
        if run.traj_df.empty:
            continue
        t = run.traj_df.copy()
        t["scenario_group"] = run.scenario_group
        t["experiment_mode"] = run.experiment_mode
        rows.append(t)
    if not rows:
        return pd.DataFrame()
    out = pd.concat(rows, ignore_index=True)
    out["subject_id"] = pd.to_numeric(out.get("subject_id"), errors="coerce")
    out["round_t"] = pd.to_numeric(out.get("round_t"), errors="coerce")
    out = out.dropna(subset=["subject_id", "round_t"]).copy()
    out["subject_id"] = out["subject_id"].astype(int)
    out["round_t"] = out["round_t"].astype(int)
    for c in [f"P_t_h_{o}" for o in OPTIONS] + ["max_preference_current", "Q_t_ai"]:
        if c in out.columns:
            out[c] = pd.to_numeric(out[c], errors="coerce")
    return out


def _figure6(
    traj_all: pd.DataFrame,
    subject_df: pd.DataFrame,
    dirs: dict[str, Path],
    fig_idx: list[dict[str, Any]],
    missing_notes: list[str],
    decision_threshold: float = 0.85,
) -> dict[str, Any]:
    need = {"subject_id", "round_t", "scenario_group", "experiment_mode", "P_t_h_Option_A", "P_t_h_Option_B", "P_t_h_Option_C"}
    if traj_all.empty or not need.issubset(set(traj_all.columns)):
        note = "Figure 6 skipped: missing required trajectory fields."
        missing_notes.append(note)
        fig_idx.append(
            {
                "figure_id": "Figure6",
                "title": "Dynamic Trajectories",
                "placement": "trajectories",
                "theoretical_question": "Temporal formation of judgment",
                "png": "",
                "pdf": "",
                "csv": "",
                "status": "skipped",
            }
        )
        return {"empty_cells": np.nan, "total_cells": np.nan, "selected_cells": 0}

    merge_cols = ["subject_id", "scenario_group", "experiment_mode", "prior_group_fixed", "decision_round"]
    meta = subject_df[merge_cols].drop_duplicates().copy()
    meta["decision_round"] = pd.to_numeric(meta["decision_round"], errors="coerce")
    t = traj_all.merge(meta, on=["subject_id", "scenario_group", "experiment_mode"], how="left")

    # 6A row-wise representative:
    # one shared subject for each (scenario_group, prior_group_fixed), then compare 4 modes.
    select_rows = []
    row_cells = [(s, p) for s in SCENARIO_ORDER for p in PRIOR_ORDER]
    for s, p in row_cells:
        drow = meta[(meta["scenario_group"] == s) & (meta["prior_group_fixed"] == p)].copy()
        drow = drow.dropna(subset=["decision_round"]).copy()
        if drow.empty:
            for m in MODE_ORDER:
                select_rows.append(
                    {
                        "scenario_group": s,
                        "experiment_mode": m,
                        "prior_group_fixed": p,
                        "selected_subject_id": np.nan,
                        "cell_n_subjects": 0,
                        "cell_n_with_trajectory": 0,
                        "cell_median_decision_round": np.nan,
                        "selected_subject_decision_round": np.nan,
                        "distance_to_median": np.nan,
                        "selection_status": "no_subject_with_decision_round",
                        "notes": "No subject with non-null decision_round in this row.",
                    }
                )
            continue

        # candidates: must have trajectory in all 4 modes for this scenario+prior row
        per_mode_sets = []
        med_vec = {}
        for m in MODE_ORDER:
            dm = drow[drow["experiment_mode"] == m].copy()
            med_vec[m] = float(dm["decision_round"].median()) if not dm.empty else np.nan
            traj_sids_m = set(
                t[
                    (t["scenario_group"] == s)
                    & (t["prior_group_fixed"] == p)
                    & (t["experiment_mode"] == m)
                ]["subject_id"].dropna().astype(int).tolist()
            )
            ids_m = set(dm["subject_id"].dropna().astype(int).tolist())
            per_mode_sets.append(ids_m.intersection(traj_sids_m))

        full_ids = set.intersection(*per_mode_sets) if per_mode_sets else set()
        if full_ids:
            piv = (
                drow[drow["subject_id"].isin(full_ids)]
                .pivot_table(index="subject_id", columns="experiment_mode", values="decision_round", aggfunc="mean")
                .reindex(columns=MODE_ORDER)
            )
            med_series = pd.Series(med_vec)
            dist = (piv - med_series).abs().sum(axis=1)
            sid = int(dist.sort_values(kind="stable").index[0])
            reason = "row_anchor_complete_4mode_closest_to_modewise_medians"
        else:
            sid = np.nan
            reason = "no_subject_with_complete_4mode_trajectory"

        for m in MODE_ORDER:
            dm = drow[drow["experiment_mode"] == m].copy()
            cell_med = float(dm["decision_round"].median()) if not dm.empty else np.nan
            if np.isfinite(sid):
                d_sub = dm[dm["subject_id"] == int(sid)]
                subj_dr = float(d_sub["decision_round"].iloc[0]) if not d_sub.empty else np.nan
                dist_to_med = abs(subj_dr - cell_med) if np.isfinite(subj_dr) and np.isfinite(cell_med) else np.nan
                has_traj = not t[
                    (t["scenario_group"] == s)
                    & (t["prior_group_fixed"] == p)
                    & (t["experiment_mode"] == m)
                    & (t["subject_id"] == int(sid))
                ].empty
                status = "selected" if has_traj else "no_valid_trajectory"
            else:
                subj_dr = np.nan
                dist_to_med = np.nan
                has_traj = False
                status = "no_valid_trajectory"

            select_rows.append(
                {
                    "scenario_group": s,
                    "experiment_mode": m,
                    "prior_group_fixed": p,
                    "selected_subject_id": int(sid) if np.isfinite(sid) else np.nan,
                    "cell_n_subjects": int(dm["subject_id"].nunique()) if not dm.empty else 0,
                    "cell_n_with_trajectory": int(
                        t[
                            (t["scenario_group"] == s)
                            & (t["prior_group_fixed"] == p)
                            & (t["experiment_mode"] == m)
                        ]["subject_id"].nunique()
                    ),
                    "cell_median_decision_round": cell_med,
                    "selected_subject_decision_round": subj_dr,
                    "distance_to_median": dist_to_med,
                    "selection_status": status,
                    "notes": reason,
                }
            )
    selected = pd.DataFrame(select_rows)
    _save_csv(selected, dirs["csv"] / "fig6_selected_representative_subjects.csv")
    total_cells = int(len(selected))
    selected_cells = int((selected["selection_status"] == "selected").sum()) if not selected.empty else 0
    empty_cells = int(total_cells - selected_cells)
    if empty_cells > 0:
        missing_notes.append(f"Figure 6A has {empty_cells}/{total_cells} cell(s) without valid trajectory.")

    if not selected.empty:
        row_labels = [(s, p) for s in SCENARIO_ORDER for p in PRIOR_ORDER]
        fig, axes = plt.subplots(len(row_labels), len(MODE_ORDER), figsize=(22, 14), sharex=True, sharey=True)
        if len(row_labels) == 1:
            axes = np.asarray([axes])
        traj_out_rows = []
        for r, (s, p) in enumerate(row_labels):
            for c, m in enumerate(MODE_ORDER):
                ax = axes[r, c]
                sel = selected[
                    (selected["scenario_group"] == s)
                    & (selected["prior_group_fixed"] == p)
                    & (selected["experiment_mode"] == m)
                ]
                if sel.empty:
                    ax.text(0.5, 0.5, "No subject", ha="center", va="center")
                    ax.axis("off")
                    continue
                if str(sel["selection_status"].iloc[0]) != "selected" or not np.isfinite(sel["selected_subject_id"].iloc[0]):
                    ax.text(0.5, 0.5, "No valid trajectory for this cell", ha="center", va="center")
                    ax.axis("off")
                    continue
                sid = int(sel["selected_subject_id"].iloc[0])
                d = t[
                    (t["scenario_group"] == s)
                    & (t["prior_group_fixed"] == p)
                    & (t["experiment_mode"] == m)
                    & (t["subject_id"] == sid)
                ].copy()
                if d.empty:
                    ax.text(0.5, 0.5, "No valid trajectory for this cell", ha="center", va="center")
                    ax.axis("off")
                    continue
                for opt in OPTIONS:
                    col = f"P_t_h_{opt}"
                    ax.plot(d["round_t"], d[col], color=_get_color(opt, "option"), linewidth=1.6, label=_short_label(opt, "option"))
                    tmp = d[["round_t", col]].rename(columns={col: "preference_value"})
                    tmp["option"] = opt
                    tmp["scenario_group"] = s
                    tmp["experiment_mode"] = m
                    tmp["prior_group_fixed"] = p
                    tmp["subject_id"] = sid
                    traj_out_rows.append(tmp)
                ax.set_title(
                    f"{_short_label(s, 'scenario')} | {_short_label(p, 'prior')} | {_short_label(m, 'mode')} | sid={sid}",
                    fontsize=10,
                )
                ax.grid(alpha=0.2, linestyle="--")
        axes[0, 0].legend(loc="upper left", fontsize=10)
        png, pdf = _save_fig(fig, dirs["fig_traj"] / "fig6A_representative_grid")
        traj_rep = pd.concat(traj_out_rows, ignore_index=True) if traj_out_rows else pd.DataFrame()
        _save_csv(traj_rep, dirs["csv"] / "fig6_preference_trajectory_data.csv")
        fig_idx.append(
            {
                "figure_id": "Figure6A",
                "title": "Median Representative Grid",
                "placement": "trajectories",
                "theoretical_question": "Representative within-cell trajectories",
                "png": str(png),
                "pdf": str(pdf),
                "csv": str(dirs["csv"] / "fig6_preference_trajectory_data.csv"),
                "status": "generated",
            }
        )
    else:
        missing_notes.append("Figure 6A: selected table is empty.")

    # selected_subject_grid report
    if not selected.empty:
        lines = ["# Selected Trajectory Subjects", ""]
        for _, r in selected.sort_values(["scenario_group", "experiment_mode", "prior_group_fixed"]).iterrows():
            sid = r["selected_subject_id"]
            sid_txt = str(int(sid)) if np.isfinite(sid) else "NA"
            cm = r["cell_median_decision_round"]
            sd = r["selected_subject_decision_round"]
            dist = r["distance_to_median"]
            cm_txt = f"{float(cm):.4f}" if np.isfinite(cm) else "NA"
            sd_txt = f"{float(sd):.4f}" if np.isfinite(sd) else "NA"
            dist_txt = f"{float(dist):.4f}" if np.isfinite(dist) else "NA"
            lines.append(f"- cell: {r['scenario_group']} x {r['experiment_mode']} x {r['prior_group_fixed']}")
            lines.append(f"  selected_subject_id: {sid_txt}")
            lines.append(f"  selection_status: {r['selection_status']}")
            lines.append(f"  cell_n_subjects: {int(r['cell_n_subjects'])} | with_trajectory: {int(r['cell_n_with_trajectory'])}")
            lines.append(f"  median_decision_round: {cm_txt} | selected_decision_round: {sd_txt} | distance: {dist_txt}")
            lines.append(f"  notes: {r['notes']}")
        (dirs["report"] / "selected_trajectory_subjects.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # 6B average preference trajectory
    long_rows = []
    for opt in OPTIONS:
        col = f"P_t_h_{opt}"
        d = t[["scenario_group", "experiment_mode", "prior_group_fixed", "round_t", col]].copy()
        d = d.rename(columns={col: "preference_value"})
        d["option"] = opt
        long_rows.append(d)
    long_pref = pd.concat(long_rows, ignore_index=True)
    long_pref["preference_value"] = pd.to_numeric(long_pref["preference_value"], errors="coerce")
    long_pref = long_pref.dropna(subset=["preference_value"]).copy()
    g = (
        long_pref.groupby(["scenario_group", "experiment_mode", "prior_group_fixed", "round_t", "option"], dropna=False)["preference_value"]
        .agg(["mean", "std", "count"])
        .reset_index()
        .rename(columns={"std": "sd", "count": "n"})
    )
    g["se"] = g["sd"] / np.sqrt(g["n"].clip(lower=1))
    g["ci_low"] = g["mean"] - 1.96 * g["se"]
    g["ci_high"] = g["mean"] + 1.96 * g["se"]
    _save_csv(g, dirs["csv"] / "fig6B_average_preference_trajectory_data.csv")
    row_labels = [(s, p) for s in SCENARIO_ORDER for p in PRIOR_ORDER]
    cell_order = row_labels
    fig, axes = plt.subplots(len(row_labels), len(MODE_ORDER), figsize=(22, 16), sharex=True, sharey=True)
    for r, (s, p) in enumerate(row_labels):
        for c, m in enumerate(MODE_ORDER):
            ax = axes[r, c]
            dsm = g[
                (g["scenario_group"] == s)
                & (g["prior_group_fixed"] == p)
                & (g["experiment_mode"] == m)
            ]
            if dsm.empty:
                ax.text(0.5, 0.5, "No data", ha="center", va="center")
                ax.axis("off")
                continue
            for opt in OPTIONS:
                dm = dsm[dsm["option"] == opt]
                if dm.empty:
                    continue
                opt_color = _get_color(opt, "option")
                ax.plot(
                    dm["round_t"],
                    dm["mean"],
                    color=opt_color,
                    linestyle="-",
                    label=_short_label(opt, "option"),
                    linewidth=1.3,
                    alpha=1.0,
                )
            ax.set_title(f"{_short_label(s, 'scenario')} | {_short_label(p, 'prior')} | {_short_label(m, 'mode')}", fontsize=11)
            _label_metric_axis(ax, "round_t", "mean preference by option")
            ax.grid(alpha=0.2, linestyle="--")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    if handles:
        axes[0, 0].legend(handles[:3], labels[:3], fontsize=10, ncol=1)
    png, pdf = _save_fig(fig, dirs["fig_traj"] / "fig6B_average_preference_trajectory")
    fig_idx.append(
        {
            "figure_id": "Figure6B",
            "title": "Average Preference Trajectory",
            "placement": "trajectories",
            "theoretical_question": "Average temporal convergence dynamics",
            "png": str(png),
            "pdf": str(pdf),
            "csv": str(dirs["csv"] / "fig6B_average_preference_trajectory_data.csv"),
            "status": "generated",
        }
    )

    # 6C margin over time
    tt = t.copy()
    pref_cols = [f"P_t_h_{o}" for o in OPTIONS]
    vals = tt[pref_cols].to_numpy(dtype=float)
    sorted_vals = np.sort(vals, axis=1)
    tt["margin_t"] = sorted_vals[:, -1] - sorted_vals[:, -2]
    g2 = (
        tt.groupby(["scenario_group", "experiment_mode", "prior_group_fixed", "round_t"], dropna=False)["margin_t"]
        .agg(["mean", "std", "count"])
        .reset_index()
        .rename(columns={"std": "sd", "count": "n"})
    )
    g2["se"] = g2["sd"] / np.sqrt(g2["n"].clip(lower=1))
    g2["ci_low"] = g2["mean"] - 1.96 * g2["se"]
    g2["ci_high"] = g2["mean"] + 1.96 * g2["se"]
    _save_csv(g2, dirs["csv"] / "fig6C_margin_over_time_data.csv")
    fig, axes = plt.subplots(2, 2, figsize=(15, 10), sharex=True, sharey=True)
    for ax, (s, p) in zip(axes.flatten(), cell_order):
        ds = g2[(g2["scenario_group"] == s) & (g2["prior_group_fixed"] == p)]
        for m in MODE_ORDER:
            color = _get_color(m, "mode")
            dm = ds[ds["experiment_mode"] == m]
            if dm.empty:
                continue
            ax.plot(dm["round_t"], dm["mean"], color=color, label=_short_label(m, "mode"), linewidth=1.6)
        ax.set_title(f"{_short_label(s, 'scenario')} | {_short_label(p, 'prior')}")
        _label_metric_axis(ax, "round_t", "margin_t")
        ax.grid(alpha=0.2, linestyle="--")
    axes[0, 0].legend(fontsize=10)
    png, pdf = _save_fig(fig, dirs["fig_traj"] / "fig6C_margin_over_time")
    fig_idx.append(
        {
            "figure_id": "Figure6C",
            "title": "Preference Margin Over Time",
            "placement": "trajectories",
            "theoretical_question": "Margin widening and decision clarity over rounds",
            "png": str(png),
            "pdf": str(pdf),
            "csv": str(dirs["csv"] / "fig6C_margin_over_time_data.csv"),
            "status": "generated",
        }
    )
    _figure6c_alt_heatmap(g2, dirs, fig_idx)

    # 6D threshold crossing
    threshold = float(decision_threshold)
    g3 = (
        tt.groupby(["scenario_group", "experiment_mode", "prior_group_fixed", "round_t"], dropna=False)["max_preference_current"]
        .agg(["mean", "std", "count"])
        .reset_index()
        .rename(columns={"std": "sd", "count": "n", "mean": "max_pref_mean"})
    )
    g3["se"] = g3["sd"] / np.sqrt(g3["n"].clip(lower=1))
    g3["ci_low"] = g3["max_pref_mean"] - 1.96 * g3["se"]
    g3["ci_high"] = g3["max_pref_mean"] + 1.96 * g3["se"]
    _save_csv(g3, dirs["csv"] / "fig6D_threshold_crossing_data.csv")
    fig, axes = plt.subplots(2, 2, figsize=(15, 10), sharex=True, sharey=True)
    for ax, (s, p) in zip(axes.flatten(), cell_order):
        ds = g3[(g3["scenario_group"] == s) & (g3["prior_group_fixed"] == p)]
        for m in MODE_ORDER:
            color = _get_color(m, "mode")
            dm = ds[ds["experiment_mode"] == m]
            if dm.empty:
                continue
            ax.plot(dm["round_t"], dm["max_pref_mean"], color=color, label=_short_label(m, "mode"), linewidth=1.6)
        ax.axhline(threshold, color="black", linestyle="--", linewidth=1.0, alpha=0.8, label="threshold")
        ax.set_title(f"{_short_label(s, 'scenario')} | {_short_label(p, 'prior')}")
        _label_metric_axis(ax, "round_t", "max_preference_t")
        ax.grid(alpha=0.2, linestyle="--")
    axes[0, 0].legend(fontsize=10)
    png, pdf = _save_fig(fig, dirs["fig_traj"] / "fig6D_threshold_crossing")
    fig_idx.append(
        {
            "figure_id": "Figure6D",
            "title": "Threshold Crossing",
            "placement": "trajectories",
            "theoretical_question": "When winning preference crosses decision threshold",
            "png": str(png),
            "pdf": str(pdf),
            "csv": str(dirs["csv"] / "fig6D_threshold_crossing_data.csv"),
            "status": "generated",
        }
    )
    _figure6d_alt_threshold_heatmap(tt, threshold, dirs, fig_idx)

    # Multi-subject spaghetti (appendix robustness)
    sub_sample_rows = []
    for s in SCENARIO_ORDER:
        for m in MODE_ORDER:
            for p in PRIOR_ORDER:
                d = meta[(meta["scenario_group"] == s) & (meta["experiment_mode"] == m) & (meta["prior_group_fixed"] == p)].copy()
                if d.empty:
                    continue
                d = d.sort_values("subject_id")
                sample = d.head(8)
                for sid in sample["subject_id"].tolist():
                    sub_sample_rows.append({"scenario_group": s, "experiment_mode": m, "prior_group_fixed": p, "subject_id": int(sid)})
    sample_df = pd.DataFrame(sub_sample_rows)
    if not sample_df.empty:
        t_sp = t.merge(sample_df, on=["subject_id", "scenario_group", "experiment_mode", "prior_group_fixed"], how="inner")
        pref_cols = [f"P_t_h_{o}" for o in OPTIONS]
        vals = t_sp[pref_cols].to_numpy(dtype=float)
        sv = np.sort(vals, axis=1)
        t_sp["margin_t"] = sv[:, -1] - sv[:, -2]
        gg = (
            t_sp.groupby(["scenario_group", "experiment_mode", "prior_group_fixed", "subject_id", "round_t"], dropna=False)["margin_t"]
            .mean()
            .reset_index()
        )
        _save_csv(gg, dirs["csv"] / "fig6_multi_subject_spaghetti_data.csv")
        fig, axes = plt.subplots(2, 2, figsize=(14, 10), sharex=True, sharey=True)
        for ax, (s, p) in zip(axes.flatten(), [(s, p) for s in SCENARIO_ORDER for p in PRIOR_ORDER]):
            ds = gg[(gg["scenario_group"] == s) & (gg["prior_group_fixed"] == p)]
            for m in MODE_ORDER:
                color = _get_color(m, "mode")
                dm = ds[ds["experiment_mode"] == m]
                if dm.empty:
                    continue
                for sid, dsub in dm.groupby("subject_id"):
                    ax.plot(dsub["round_t"], dsub["margin_t"], color=color, alpha=0.10, linewidth=0.7)
                dmean = dm.groupby("round_t", dropna=False)["margin_t"].mean().reset_index()
                ax.plot(dmean["round_t"], dmean["margin_t"], color=color, linewidth=2.0, label=_short_label(m, "mode"))
            ax.set_title(f"{_short_label(s, 'scenario')} | {_short_label(p, 'prior')}")
            ax.grid(alpha=0.2, linestyle="--")
        axes[0, 0].legend(fontsize=10)
        png, pdf = _save_fig(fig, dirs["fig_appendix"] / "fig6_multi_subject_spaghetti")
        fig_idx.append(
            {
                "figure_id": "Figure6_spaghetti",
                "title": "Multi-subject Spaghetti",
                "placement": "appendix",
                "theoretical_question": "Trajectory robustness beyond single representative",
                "png": str(png),
                "pdf": str(pdf),
                "csv": str(dirs["csv"] / "fig6_multi_subject_spaghetti_data.csv"),
                "status": "generated",
            }
        )

    return {"empty_cells": empty_cells, "total_cells": total_cells, "selected_cells": selected_cells}


def _figure7(subject_df: pd.DataFrame, dirs: dict[str, Path], fig_idx: list[dict[str, Any]]) -> None:
    metrics = ["attention_shift", "evaluation_revision", "decision_round", "preference_margin"]
    parts = []
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    for ax, metric in zip(axes.flatten(), metrics):
        s = _agg_with_ci(subject_df, ["scenario_group", "experiment_mode"], metric)
        _point_with_ci(
            ax,
            s,
            "scenario_group",
            "experiment_mode",
            metric,
            metric,
            metric,
            SCENARIO_ORDER,
            MODE_ORDER,
        )
        parts.append(s)
    axes[0, 1].legend(title="Mode", fontsize=10)
    png, pdf = _save_fig(fig, dirs["fig_mod"] / "fig7_conflict_moderation")
    out = pd.concat(parts, ignore_index=True)
    _save_csv(out, dirs["csv"] / "fig7_conflict_moderation_data.csv")
    fig_idx.append(
        {
            "figure_id": "Figure7",
            "title": "Conflict Moderation",
            "placement": "moderation",
            "theoretical_question": "Conflict as amplifier of AI reshaping",
            "png": str(png),
            "pdf": str(pdf),
            "csv": str(dirs["csv"] / "fig7_conflict_moderation_data.csv"),
            "status": "generated",
        }
    )
    _figure7_alt_slope(subject_df, dirs, fig_idx)


def _figure8(subject_df: pd.DataFrame, dirs: dict[str, Path], fig_idx: list[dict[str, Any]], missing_notes: list[str]) -> None:
    if "prior_group_fixed" not in subject_df.columns or subject_df["prior_group_fixed"].isna().all():
        missing_notes.append("Figure 8 skipped: prior_group_fixed missing.")
        fig_idx.append(
            {
                "figure_id": "Figure8",
                "title": "Prior Moderation",
                "placement": "moderation",
                "theoretical_question": "Fixed prior strength moderation",
                "png": "",
                "pdf": "",
                "csv": "",
                "status": "skipped",
            }
        )
        return
    metrics = ["decision_round", "preference_margin", "final_alignment_to_ai"]
    parts = []
    fig, axes = plt.subplots(2, 3, figsize=(16, 9), sharey=False)
    for i, metric in enumerate(metrics):
        for j, scenario in enumerate(SCENARIO_ORDER):
            ax = axes[j, i]
            d = subject_df[subject_df["scenario_group"] == scenario].copy()
            if metric == "final_alignment_to_ai":
                d = d[d["experiment_mode"] != "human_only"].copy()
            s = _agg_with_ci(d, ["prior_group_fixed", "experiment_mode"], metric)
            _point_with_ci(
                ax,
                s,
                "prior_group_fixed",
                "experiment_mode",
                metric,
                f"{scenario} | {metric}",
                metric,
                PRIOR_ORDER,
                MODE_ORDER,
            )
            parts.append(s.assign(scenario_group=scenario))
    axes[0, 2].legend(title="Mode", fontsize=10)
    png, pdf = _save_fig(fig, dirs["fig_mod"] / "fig8_prior_moderation")
    out = pd.concat(parts, ignore_index=True)
    _save_csv(out, dirs["csv"] / "fig8_prior_moderation_data.csv")
    fig_idx.append(
        {
            "figure_id": "Figure8",
            "title": "Prior Moderation",
            "placement": "moderation",
            "theoretical_question": "How fixed prior changes pathway effects",
            "png": str(png),
            "pdf": str(pdf),
            "csv": str(dirs["csv"] / "fig8_prior_moderation_data.csv"),
            "status": "generated",
        }
    )
    _figure8_alt_radar(out, dirs, fig_idx)


def _figure9(subject_df: pd.DataFrame, dirs: dict[str, Path], fig_idx: list[dict[str, Any]], missing_notes: list[str]) -> None:
    needed = ["mean_ai_confidence", "confidence_weighted_attention_pull", "confidence_uncertainty_component"]
    miss = [c for c in needed if c not in subject_df.columns]
    if miss:
        missing_notes.append(f"Figure 9 skipped: missing columns {miss}.")
        fig_idx.append(
            {
                "figure_id": "Figure9",
                "title": "Confidence Gate",
                "placement": "confidence",
                "theoretical_question": "Q_AI as confidence gate",
                "png": "",
                "pdf": "",
                "csv": "",
                "status": "skipped",
            }
        )
        return
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    parts = []
    dA = subject_df[subject_df["experiment_mode"] != "human_only"].copy()
    sA = _agg_with_ci(dA, ["experiment_mode", "scenario_group"], "mean_ai_confidence")
    _point_with_ci(axes[0, 0], sA, "experiment_mode", "scenario_group", "mean_ai_confidence", "Panel A. Mean AI Confidence", "mean_ai_confidence", MODE_ORDER[1:], SCENARIO_ORDER)
    parts.append(sA)

    dB = subject_df[subject_df["experiment_mode"].isin(["attention_only", "full_ai"])].copy()
    sB = _agg_with_ci(dB, ["experiment_mode", "scenario_group"], "confidence_weighted_attention_pull")
    _point_with_ci(
        axes[0, 1],
        sB,
        "experiment_mode",
        "scenario_group",
        "confidence_weighted_attention_pull",
        "Panel B. Confidence-weighted Attention Pull",
        "confidence_weighted_attention_pull",
        ["attention_only", "full_ai"],
        SCENARIO_ORDER,
    )
    parts.append(sB)

    dC = subject_df[subject_df["experiment_mode"] != "human_only"].copy()
    sC = _agg_with_ci(dC, ["experiment_mode", "scenario_group"], "confidence_uncertainty_component")
    _point_with_ci(
        axes[1, 0],
        sC,
        "experiment_mode",
        "scenario_group",
        "confidence_uncertainty_component",
        "Panel C. Confidence Uncertainty Component",
        "confidence_uncertainty_component",
        MODE_ORDER[1:],
        SCENARIO_ORDER,
    )
    parts.append(sC)

    if "confidence_volatility" in subject_df.columns:
        sD = _agg_with_ci(dC, ["experiment_mode", "scenario_group"], "confidence_volatility")
        _point_with_ci(
            axes[1, 1],
            sD,
            "experiment_mode",
            "scenario_group",
            "confidence_volatility",
            "Panel D. Confidence Volatility",
            "confidence_volatility",
            MODE_ORDER[1:],
            SCENARIO_ORDER,
        )
        parts.append(sD)
    else:
        axes[1, 1].text(0.5, 0.5, "confidence_volatility not available", ha="center", va="center")
        axes[1, 1].axis("off")
    axes[0, 1].legend(title="SC", fontsize=10)
    png, pdf = _save_fig(fig, dirs["fig_conf"] / "fig9_confidence_gate")
    out = pd.concat(parts, ignore_index=True)
    _save_csv(out, dirs["csv"] / "fig9_confidence_gate_data.csv")
    fig_idx.append(
        {
            "figure_id": "Figure9",
            "title": "Confidence Gate",
            "placement": "confidence",
            "theoretical_question": "Does Q_AI gate pathway influence?",
            "png": str(png),
            "pdf": str(pdf),
            "csv": str(dirs["csv"] / "fig9_confidence_gate_data.csv"),
            "status": "generated",
        }
    )
    _figure9_alt_bubble(subject_df, dirs, fig_idx)


def _appendix_dashboards(subject_df: pd.DataFrame, dirs: dict[str, Path], fig_idx: list[dict[str, Any]]) -> None:
    # A1 full dashboard
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    parts = []
    for ax, metric in zip(axes.flatten(), CORE_METRICS):
        d_metric = subject_df.copy()
        if metric == "final_alignment_to_ai":
            d_metric = d_metric[d_metric["experiment_mode"] != "human_only"].copy()
        s = _agg_with_ci(d_metric, ["experiment_mode", "scenario_group"], metric)
        _bar_with_ci(ax, s, "experiment_mode", "scenario_group", metric, metric, MODE_ORDER, SCENARIO_ORDER)
        parts.append(s)
    axes.flatten()[-1].axis("off")
    axes[0, 0].legend(title="SC")
    png, pdf = _save_fig(fig, dirs["fig_appendix"] / "figA1_full_dashboard")
    _save_csv(pd.concat(parts, ignore_index=True), dirs["csv"] / "figA1_full_dashboard_data.csv")
    fig_idx.append(
        {
            "figure_id": "FigureA1",
            "title": "Full Dashboard",
            "placement": "appendix",
            "theoretical_question": "Compact all-main-metrics summary",
            "png": str(png),
            "pdf": str(pdf),
            "csv": str(dirs["csv"] / "figA1_full_dashboard_data.csv"),
            "status": "generated",
        }
    )

    # A2 prior dashboard
    if "prior_group_fixed" in subject_df.columns:
        fig, axes = plt.subplots(2, 3, figsize=(16, 10))
        parts = []
        for ax, metric in zip(axes.flatten(), CORE_METRICS):
            d_metric = subject_df.copy()
            if metric == "final_alignment_to_ai":
                d_metric = d_metric[d_metric["experiment_mode"] != "human_only"].copy()
            s = _agg_with_ci(d_metric, ["experiment_mode", "prior_group_fixed"], metric)
            _bar_with_ci(ax, s, "experiment_mode", "prior_group_fixed", metric, metric, MODE_ORDER, PRIOR_ORDER)
            parts.append(s)
        axes.flatten()[-1].axis("off")
        axes[0, 0].legend(title="Prior")
        png, pdf = _save_fig(fig, dirs["fig_appendix"] / "figA2_full_prior_dashboard")
        _save_csv(pd.concat(parts, ignore_index=True), dirs["csv"] / "figA2_full_prior_dashboard_data.csv")
        fig_idx.append(
            {
                "figure_id": "FigureA2",
                "title": "Full Prior Dashboard",
                "placement": "appendix",
                "theoretical_question": "Prior-fixed heterogeneity overview",
                "png": str(png),
                "pdf": str(pdf),
                "csv": str(dirs["csv"] / "figA2_full_prior_dashboard_data.csv"),
                "status": "generated",
            }
        )

    # A3 distributions per metric
    rng = np.random.default_rng(42)
    for metric in CORE_METRICS:
        d = subject_df[["experiment_mode", "scenario_group", "prior_group_fixed", metric]].copy()
        if metric == "final_alignment_to_ai":
            d = d[d["experiment_mode"] != "human_only"].copy()
        d[metric] = pd.to_numeric(d[metric], errors="coerce")
        d = d.dropna(subset=[metric]).copy()
        if d.empty:
            continue
        fig, axes = plt.subplots(1, 3, figsize=(15, 4))
        groups = [d[d["experiment_mode"] == m][metric].to_numpy(dtype=float) for m in MODE_ORDER if not d[d["experiment_mode"] == m].empty]
        labels = [m for m in MODE_ORDER if not d[d["experiment_mode"] == m].empty]
        if groups:
            positions = list(np.arange(1, len(labels) + 1))
            axes[0].boxplot(groups, tick_labels=labels, showfliers=False)
            axes[0].set_xticks(np.arange(1, len(labels) + 1))
            axes[0].set_xticklabels([_short_label(m, "mode") for m in labels], rotation=0, ha="center")
            _safe_violinplot(
                ax=axes[1],
                groups=groups,
                positions=positions,
                labels=labels,
                palette_type="mode",
                context="AppendixA3",
                metric=metric,
            )
            axes[1].set_xticks(np.arange(1, len(labels) + 1))
            axes[1].set_xticklabels([_short_label(m, "mode") for m in labels], rotation=0, ha="center")
            for i, m in enumerate(labels):
                vals = d[d["experiment_mode"] == m][metric].to_numpy(dtype=float)
                jitter = rng.normal(0, 0.05, size=len(vals))
                axes[2].scatter(np.full(len(vals), i + 1) + jitter, vals, s=9, alpha=0.3, color=_get_color(m, "mode"))
            axes[2].set_xticks(np.arange(1, len(labels) + 1))
            axes[2].set_xticklabels([_short_label(m, "mode") for m in labels], rotation=0, ha="center")
        axes[0].set_title("Box")
        axes[1].set_title("Violin")
        axes[2].set_title("Jitter")
        for ax in axes:
            ax.set_ylabel(_pretty_label(metric))
            ax.grid(axis="y", linestyle="--", alpha=0.2)
        png, pdf = _save_fig(fig, dirs["fig_dist"] / f"figA3_distribution_{metric}")
        _save_csv(d, dirs["csv"] / f"figA3_distribution_{metric}_data.csv")
        fig_idx.append(
            {
                "figure_id": f"FigureA3_{metric}",
                "title": f"Distribution {metric}",
                "placement": "distributions",
                "theoretical_question": "Distributional robustness",
                "png": str(png),
                "pdf": str(pdf),
                "csv": str(dirs["csv"] / f"figA3_distribution_{metric}_data.csv"),
                "status": "generated",
            }
        )


def _heatmaps(subject_df: pd.DataFrame, dirs: dict[str, Path], fig_idx: list[dict[str, Any]]) -> None:
    for metric in CORE_METRICS:
        d = subject_df.copy()
        if metric == "final_alignment_to_ai":
            d = d[d["experiment_mode"] != "human_only"].copy()
        d[metric] = pd.to_numeric(d[metric], errors="coerce")
        d = d.dropna(subset=[metric]).copy()
        if d.empty:
            continue

        # mode x scenario
        p1 = d.pivot_table(index="experiment_mode", columns="scenario_group", values=metric, aggfunc="mean").reindex(index=MODE_ORDER, columns=SCENARIO_ORDER)
        fig, ax = plt.subplots(figsize=(5.5, 4.5))
        im = ax.imshow(p1.to_numpy(dtype=float), cmap="coolwarm")
        ax.set_xticks(range(len(p1.columns)))
        ax.set_xticklabels([_short_label(c, "scenario") for c in p1.columns], rotation=0, ha="center")
        ax.set_yticks(range(len(p1.index)))
        ax.set_yticklabels([_short_label(i, "mode") for i in p1.index])
        ax.set_title(f"{_pretty_label(metric)}: Mode X Scenario")
        fig.colorbar(im, ax=ax)
        _save_fig_no_title(fig, dirs["fig_heat"] / f"figA4_mode_scenario_heatmap_{metric}")
        png, pdf = _save_fig(fig, dirs["fig_heat"] / f"figA4_mode_scenario_heatmap_{metric}")
        _save_csv(p1.reset_index().rename(columns={"experiment_mode": "row"}), dirs["csv"] / f"figA4_mode_scenario_heatmap_{metric}_data.csv")
        fig_idx.append(
            {
                "figure_id": f"FigureA4_mode_scenario_{metric}",
                "title": f"Heatmap mode x scenario ({metric})",
                "placement": "heatmaps",
                "theoretical_question": "Cell mean pattern by mode and scenario",
                "png": str(png),
                "pdf": str(pdf),
                "csv": str(dirs["csv"] / f"figA4_mode_scenario_heatmap_{metric}_data.csv"),
                "status": "generated",
            }
        )

        # mode x prior
        p2 = d.pivot_table(index="experiment_mode", columns="prior_group_fixed", values=metric, aggfunc="mean").reindex(index=MODE_ORDER)
        if not p2.empty:
            p2 = p2.reindex(columns=[c for c in PRIOR_ORDER if c in p2.columns])
            fig, ax = plt.subplots(figsize=(5.5, 4.5))
            im = ax.imshow(p2.to_numpy(dtype=float), cmap="coolwarm")
            ax.set_xticks(range(len(p2.columns)))
            ax.set_xticklabels([_short_label(c, "prior") for c in p2.columns], rotation=0, ha="center")
            ax.set_yticks(range(len(p2.index)))
            ax.set_yticklabels([_short_label(i, "mode") for i in p2.index])
            ax.set_title(f"{_pretty_label(metric)}: Mode X Prior")
            fig.colorbar(im, ax=ax)
            _save_fig_no_title(fig, dirs["fig_heat"] / f"figA4_mode_prior_heatmap_{metric}")
            png, pdf = _save_fig(fig, dirs["fig_heat"] / f"figA4_mode_prior_heatmap_{metric}")
            _save_csv(p2.reset_index().rename(columns={"experiment_mode": "row"}), dirs["csv"] / f"figA4_mode_prior_heatmap_{metric}_data.csv")
            fig_idx.append(
                {
                    "figure_id": f"FigureA4_mode_prior_{metric}",
                    "title": f"Heatmap mode x prior ({metric})",
                    "placement": "heatmaps",
                    "theoretical_question": "Prior-conditioned mode pattern",
                    "png": str(png),
                    "pdf": str(pdf),
                    "csv": str(dirs["csv"] / f"figA4_mode_prior_heatmap_{metric}_data.csv"),
                    "status": "generated",
                }
            )

        # scenario x prior within each mode
        rows = []
        for mode in MODE_ORDER:
            dm = d[d["experiment_mode"] == mode]
            if dm.empty:
                continue
            p3 = dm.pivot_table(index="scenario_group", columns="prior_group_fixed", values=metric, aggfunc="mean").reindex(index=SCENARIO_ORDER)
            p3 = p3.reindex(columns=[c for c in PRIOR_ORDER if c in p3.columns])
            if p3.empty:
                continue
            fig, ax = plt.subplots(figsize=(5.5, 4.5))
            im = ax.imshow(p3.to_numpy(dtype=float), cmap="coolwarm")
            ax.set_xticks(range(len(p3.columns)))
            ax.set_xticklabels([_short_label(c, "prior") for c in p3.columns], rotation=0, ha="center")
            ax.set_yticks(range(len(p3.index)))
            ax.set_yticklabels([_short_label(i, "scenario") for i in p3.index])
            ax.set_title(f"{_pretty_label(metric)}: Scenario X Prior | {_short_label(mode, 'mode')}")
            fig.colorbar(im, ax=ax)
            _save_fig_no_title(fig, dirs["fig_heat"] / f"figA4_scenario_prior_within_mode_{mode}_{metric}")
            png, pdf = _save_fig(fig, dirs["fig_heat"] / f"figA4_scenario_prior_within_mode_{mode}_{metric}")
            tmp = p3.reset_index().rename(columns={"scenario_group": "row"})
            tmp["mode"] = mode
            rows.append(tmp)
            fig_idx.append(
                {
                    "figure_id": f"FigureA4_scenario_prior_{mode}_{metric}",
                    "title": f"Heatmap scenario x prior within {mode} ({metric})",
                    "placement": "heatmaps",
                    "theoretical_question": "Scenario-prior interaction per mode",
                    "png": str(png),
                    "pdf": str(pdf),
                    "csv": str(dirs["csv"] / f"figA4_scenario_prior_within_mode_{metric}_data.csv"),
                    "status": "generated",
                }
            )
        if rows:
            _save_csv(pd.concat(rows, ignore_index=True), dirs["csv"] / f"figA4_scenario_prior_within_mode_{metric}_data.csv")


def _diagnostics(subject_df: pd.DataFrame, dirs: dict[str, Path], fig_idx: list[dict[str, Any]]) -> None:
    corr_cols = CORE_METRICS + [
        c
        for c in [
            "mean_ai_confidence",
            "confidence_weighted_attention_pull",
            "confidence_uncertainty_component",
            "mean_uncertainty",
            "mean_sigma_noise",
        ]
        if c in subject_df.columns
    ]
    corr_df = subject_df[corr_cols].copy()
    if "final_alignment_to_ai" in corr_df.columns:
        corr_df = corr_df.copy()
        corr_df.loc[subject_df["experiment_mode"] == "human_only", "final_alignment_to_ai"] = np.nan
    corr_df = corr_df.apply(pd.to_numeric, errors="coerce")
    corr = corr_df.corr(numeric_only=True)
    _save_csv(corr.reset_index().rename(columns={"index": "variable"}), dirs["csv"] / "figA5_correlation_matrix.csv")
    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(corr.to_numpy(dtype=float), cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr.columns)))
    ax.set_xticklabels(corr.columns, rotation=0, ha="center")
    ax.set_yticks(range(len(corr.index)))
    ax.set_yticklabels(corr.index)
    ax.set_title("Correlation Heatmap")
    fig.colorbar(im, ax=ax)
    _save_fig_no_title(fig, dirs["fig_diag"] / "figA5_correlation_heatmap")
    png, pdf = _save_fig(fig, dirs["fig_diag"] / "figA5_correlation_heatmap")
    fig_idx.append(
        {
            "figure_id": "FigureA5",
            "title": "Correlation Heatmap",
            "placement": "diagnostics",
            "theoretical_question": "Associations among key mechanism/outcome metrics",
            "png": str(png),
            "pdf": str(pdf),
            "csv": str(dirs["csv"] / "figA5_correlation_matrix.csv"),
            "status": "generated",
        }
    )

    specs = [
        {
            "x": "confidence_weighted_attention_pull",
            "y": "attention_shift",
            "mech_modes": ["attention_only", "full_ai"],
            "exclude_human": False,
        },
        {
            "x": "attention_shift",
            "y": "decision_round",
            "mech_modes": ["attention_only", "full_ai"],
            "exclude_human": False,
        },
        {
            "x": "evaluation_revision",
            "y": "decision_round",
            "mech_modes": ["evaluation_only", "full_ai"],
            "exclude_human": False,
        },
        {
            "x": "evaluation_revision",
            "y": "preference_margin",
            "mech_modes": ["evaluation_only", "full_ai"],
            "exclude_human": False,
        },
        {
            "x": "final_alignment_to_ai",
            "y": "preference_margin",
            "mech_modes": ["attention_only", "evaluation_only", "full_ai"],
            "exclude_human": True,
        },
        {
            "x": "confidence_uncertainty_component",
            "y": "decision_round",
            "mech_modes": ["attention_only", "evaluation_only", "full_ai"],
            "exclude_human": True,
        },
    ]

    def _scatter_plot(
        data: pd.DataFrame,
        x: str,
        y: str,
        title: str,
        stem_name: str,
        figure_id: str,
    ) -> None:
        if data.empty:
            return
        fig, ax = plt.subplots(figsize=(6.8, 5))
        for m in MODE_ORDER:
            dm = data[data["experiment_mode"] == m]
            if dm.empty:
                continue
            ax.scatter(dm[x], dm[y], s=13, alpha=0.45, color=_get_color(m, "mode"), label=_short_label(m, "mode"))
        xs = data[x].to_numpy(dtype=float)
        ys = data[y].to_numpy(dtype=float)
        if xs.size >= 2:
            coef = np.polyfit(xs, ys, deg=1)
            xg = np.linspace(float(np.min(xs)), float(np.max(xs)), 200)
            yg = coef[0] * xg + coef[1]
            ax.plot(xg, yg, color="#222222", linewidth=1.4)
            r = float(np.corrcoef(xs, ys)[0, 1])
        else:
            r = np.nan
        ax.set_title(f"{_pretty_label(title)} (r={r:.3f})")
        _label_metric_axis(ax, x, y)
        ax.legend(fontsize=10)
        ax.grid(alpha=0.2, linestyle="--")
        _save_fig_no_title(fig, dirs["fig_diag_scatter"] / stem_name)
        png, pdf = _save_fig(fig, dirs["fig_diag_scatter"] / stem_name)
        csv_path = dirs["csv"] / f"{stem_name}_data.csv"
        _save_csv(data, csv_path)
        fig_idx.append(
            {
                "figure_id": figure_id,
                "title": title,
                "placement": "diagnostics",
                "theoretical_question": "Mechanism-outcome association diagnostic",
                "png": str(png),
                "pdf": str(pdf),
                "csv": str(csv_path),
                "status": "generated",
            }
        )

    for sp in specs:
        x = sp["x"]
        y = sp["y"]
        if x not in subject_df.columns or y not in subject_df.columns:
            continue
        d = subject_df[[x, y, "experiment_mode", "scenario_group"]].copy()
        if sp["exclude_human"]:
            d = d[d["experiment_mode"] != "human_only"].copy()
        d[x] = pd.to_numeric(d[x], errors="coerce")
        d[y] = pd.to_numeric(d[y], errors="coerce")
        d = d.dropna(subset=[x, y]).copy()
        if d.empty:
            continue

        pooled = d.copy()
        _scatter_plot(
            pooled,
            x=x,
            y=y,
            title=f"{x} vs {y} | pooled diagnostic",
            stem_name=f"figA5_scatter_pooled_{x}_vs_{y}",
            figure_id=f"FigureA5_pooled_{x}_{y}",
        )

        mech = d[d["experiment_mode"].isin(sp["mech_modes"])].copy()
        if not mech.empty:
            _scatter_plot(
                mech,
                x=x,
                y=y,
                title=f"{x} vs {y} | mechanism-valid subset",
                stem_name=f"figA5_scatter_mechvalid_{x}_vs_{y}",
                figure_id=f"FigureA5_mechvalid_{x}_{y}",
            )


def _effect_size_forest(subject_df: pd.DataFrame, dirs: dict[str, Path], fig_idx: list[dict[str, Any]]) -> None:
    comparisons = [
        ("attention_only", "human_only"),
        ("evaluation_only", "human_only"),
        ("full_ai", "human_only"),
        ("evaluation_only", "attention_only"),
        ("full_ai", "evaluation_only"),
        ("full_ai", "attention_only"),
    ]
    rows = []
    for metric in CORE_METRICS:
        for a, b in comparisons:
            if metric == "final_alignment_to_ai" and ("human_only" in {a, b}):
                rows.append(
                    {
                        "metric": metric,
                        "comparison": f"{a} vs {b}",
                        "cohens_d": np.nan,
                        "ci_low": np.nan,
                        "ci_high": np.nan,
                        "n_a": 0,
                        "n_b": 0,
                    }
                )
                continue
            xa = pd.to_numeric(subject_df[subject_df["experiment_mode"] == a][metric], errors="coerce").dropna().to_numpy(dtype=float)
            xb = pd.to_numeric(subject_df[subject_df["experiment_mode"] == b][metric], errors="coerce").dropna().to_numpy(dtype=float)
            if xa.size < 3 or xb.size < 3:
                d = np.nan
                ci_low = np.nan
                ci_high = np.nan
            else:
                va = float(np.var(xa, ddof=1))
                vb = float(np.var(xb, ddof=1))
                sp = np.sqrt(((xa.size - 1) * va + (xb.size - 1) * vb) / (xa.size + xb.size - 2))
                d = (float(np.mean(xa)) - float(np.mean(xb))) / sp if sp > 1e-12 else np.nan
                if np.isfinite(d):
                    se_d = np.sqrt((xa.size + xb.size) / (xa.size * xb.size) + (d**2) / (2 * (xa.size + xb.size - 2)))
                    ci_low = d - 1.96 * se_d
                    ci_high = d + 1.96 * se_d
                else:
                    ci_low = np.nan
                    ci_high = np.nan
            rows.append(
                {
                    "metric": metric,
                    "comparison": f"{a} vs {b}",
                    "cohens_d": d,
                    "ci_low": ci_low,
                    "ci_high": ci_high,
                    "n_a": int(xa.size),
                    "n_b": int(xb.size),
                }
            )
    eff = pd.DataFrame(rows)
    _save_csv(eff, dirs["csv"] / "figA6_effect_size_data.csv")
    plot = eff.dropna(subset=["cohens_d"]).copy().reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(10, 8))
    y = np.arange(len(plot))
    ax.errorbar(
        plot["cohens_d"],
        y,
        xerr=np.vstack([plot["cohens_d"] - plot["ci_low"], plot["ci_high"] - plot["cohens_d"]]),
        fmt="o",
        color=_get_color("full_ai", "mode"),
        capsize=3,
    )
    ax.axvline(0.0, color="black", linestyle="--", linewidth=1.0)
    labels = [f"{r.metric}: {r.comparison}" for r in plot.itertuples()]
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=10)
    ax.set_xlabel("Cohen's D (95% CI)")
    ax.set_title("Effect Size Forest Plot")
    ax.grid(axis="x", linestyle="--", alpha=0.25)
    png, pdf = _save_fig(fig, dirs["fig_eff"] / "figA6_effect_size_forest")
    fig_idx.append(
        {
            "figure_id": "FigureA6",
            "title": "Effect Size Forest",
            "placement": "effect_sizes",
            "theoretical_question": "Standardized magnitude across mechanism contrasts",
            "png": str(png),
            "pdf": str(pdf),
            "csv": str(dirs["csv"] / "figA6_effect_size_data.csv"),
            "status": "generated",
        }
    )


def _attribute_option_figures(
    traj_all: pd.DataFrame,
    subject_df: pd.DataFrame,
    dirs: dict[str, Path],
    fig_idx: list[dict[str, Any]],
    missing_notes: list[str],
) -> None:
    # attribute-level
    w_cols = [f"W_t_h_{a}" for a in ATTRS]
    w0_cols = [f"W0_h_{a}" for a in ATTRS]
    a_cols = [f"A_t_ai_{a}" for a in ATTRS]
    if all(c in traj_all.columns for c in w_cols + w0_cols + a_cols):
        t = traj_all.copy()
        for c in w_cols + w0_cols + a_cols:
            t[c] = pd.to_numeric(t[c], errors="coerce")
        rows = []
        for _, r in t.iterrows():
            for a in ATTRS:
                rows.append(
                    {
                        "scenario_group": r["scenario_group"],
                        "experiment_mode": r["experiment_mode"],
                        "attribute": a,
                        "attention_weight": r[f"W_t_h_{a}"],
                        "attention_shift_abs": abs(float(r[f"W_t_h_{a}"]) - float(r[f"W0_h_{a}"])) if np.isfinite(r[f"W_t_h_{a}"]) and np.isfinite(r[f"W0_h_{a}"]) else np.nan,
                        "ai_attention": r[f"A_t_ai_{a}"],
                    }
                )
        adf = pd.DataFrame(rows)
        _save_csv(adf, dirs["csv"] / "attribute_attention_long.csv")

        # trajectory by attribute (mean over round)
        gt = (
            t.groupby(["scenario_group", "experiment_mode", "round_t"], dropna=False)[w_cols]
            .mean()
            .reset_index()
        )
        long = gt.melt(id_vars=["scenario_group", "experiment_mode", "round_t"], value_vars=w_cols, var_name="attribute", value_name="mean_weight")
        long["attribute"] = long["attribute"].str.replace("W_t_h_", "", regex=False)
        _save_csv(long, dirs["csv"] / "attribute_attention_trajectory_data.csv")
        fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)
        for ax, scenario in zip(axes, SCENARIO_ORDER):
            ds = long[long["scenario_group"] == scenario]
            for attr in ATTRS:
                dd = ds[(ds["experiment_mode"] == "full_ai") & (ds["attribute"] == attr)]
                if dd.empty:
                    continue
                ax.plot(dd["round_t"], dd["mean_weight"], label=_short_label(attr, "attribute"), color=_get_color(attr, "attribute"))
            ax.set_title(f"{_short_label(scenario, 'scenario')} | {_short_label('full_ai', 'mode')}")
            _label_metric_axis(ax, "round_t", "mean W_t_h")
            ax.grid(alpha=0.2, linestyle="--")
        axes[1].legend(fontsize=10)
        _save_fig_no_title(fig, dirs["fig_appendix_attr"] / "attribute_attention_weight_trajectory")
        png, pdf = _save_fig(fig, dirs["fig_appendix_attr"] / "attribute_attention_weight_trajectory")
        fig_idx.append(
            {
                "figure_id": "Attr1",
                "title": "Attribute Attention Weight Trajectory",
                "placement": "appendix",
                "theoretical_question": "How attribute attention evolves over rounds",
                "png": str(png),
                "pdf": str(pdf),
                "csv": str(dirs["csv"] / "attribute_attention_trajectory_data.csv"),
                "status": "generated",
            }
        )

        piv = adf.groupby(["experiment_mode", "attribute"], dropna=False)["attention_shift_abs"].mean().unstack()
        fig, ax = plt.subplots(figsize=(8, 4.5))
        im = ax.imshow(piv.to_numpy(dtype=float), cmap="YlGnBu")
        ax.set_xticks(range(len(piv.columns)))
        ax.set_xticklabels([_short_label(c, "attribute") for c in piv.columns], rotation=0, ha="center")
        ax.set_yticks(range(len(piv.index)))
        ax.set_yticklabels([_short_label(i, "mode") for i in piv.index])
        ax.set_title("Attribute Attention Shift Heatmap")
        fig.colorbar(im, ax=ax)
        _save_fig_no_title(fig, dirs["fig_appendix_attr"] / "attribute_attention_shift_heatmap")
        png, pdf = _save_fig(fig, dirs["fig_appendix_attr"] / "attribute_attention_shift_heatmap")
        fig_idx.append(
            {
                "figure_id": "Attr2",
                "title": "Attribute Attention Shift Heatmap",
                "placement": "appendix",
                "theoretical_question": "Attribute-level pathway shift intensity",
                "png": str(png),
                "pdf": str(pdf),
                "csv": str(dirs["csv"] / "attribute_attention_long.csv"),
                "status": "generated",
            }
        )

        if "Q_t_ai" in t.columns:
            t["Q_t_ai"] = pd.to_numeric(t["Q_t_ai"], errors="coerce")
            rows = []
            for _, r in t.iterrows():
                q = r["Q_t_ai"]
                if not np.isfinite(q):
                    continue
                for a in ATTRS:
                    wv = r[f"W_t_h_{a}"]
                    av = r[f"A_t_ai_{a}"]
                    if np.isfinite(wv) and np.isfinite(av):
                        rows.append(
                            {
                                "scenario_group": r["scenario_group"],
                                "experiment_mode": r["experiment_mode"],
                                "attribute": a,
                                "confidence_weighted_pull": float(q) * abs(float(av) - float(wv)),
                            }
                        )
            cdf = pd.DataFrame(rows)
            _save_csv(cdf, dirs["csv"] / "attribute_confidence_gate_long.csv")
            piv = cdf.groupby(["experiment_mode", "attribute"], dropna=False)["confidence_weighted_pull"].mean().unstack()
            fig, ax = plt.subplots(figsize=(8, 4.5))
            im = ax.imshow(piv.to_numpy(dtype=float), cmap="PuBuGn")
            ax.set_xticks(range(len(piv.columns)))
            ax.set_xticklabels([_short_label(c, "attribute") for c in piv.columns], rotation=0, ha="center")
            ax.set_yticks(range(len(piv.index)))
            ax.set_yticklabels([_short_label(i, "mode") for i in piv.index])
            ax.set_title("Confidence-weighted Attention Pull by Attribute")
            fig.colorbar(im, ax=ax)
            _save_fig_no_title(fig, dirs["fig_appendix_attr"] / "attribute_confidence_gate_plot")
            png, pdf = _save_fig(fig, dirs["fig_appendix_attr"] / "attribute_confidence_gate_plot")
            fig_idx.append(
                {
                    "figure_id": "Attr3",
                    "title": "Attribute Confidence Gate",
                    "placement": "appendix",
                    "theoretical_question": "Q-gated attribute pull intensity",
                    "png": str(png),
                    "pdf": str(pdf),
                    "csv": str(dirs["csv"] / "attribute_confidence_gate_long.csv"),
                    "status": "generated",
                }
            )

        # low/high difference
        low = adf[adf["scenario_group"] == "low_conflict"].groupby(["experiment_mode", "attribute"])["attention_shift_abs"].mean()
        high = adf[adf["scenario_group"] == "high_conflict"].groupby(["experiment_mode", "attribute"])["attention_shift_abs"].mean()
        diff = (high - low).reset_index(name="diff_high_minus_low")
        _save_csv(diff, dirs["csv"] / "attribute_low_high_diff.csv")
        piv = diff.pivot(index="experiment_mode", columns="attribute", values="diff_high_minus_low")
        fig, ax = plt.subplots(figsize=(8, 4.5))
        im = ax.imshow(piv.to_numpy(dtype=float), cmap="coolwarm")
        ax.set_xticks(range(len(piv.columns)))
        ax.set_xticklabels([_short_label(c, "attribute") for c in piv.columns], rotation=0, ha="center")
        ax.set_yticks(range(len(piv.index)))
        ax.set_yticklabels([_short_label(i, "mode") for i in piv.index])
        ax.set_title("Low vs High Attribute Difference Heatmap")
        fig.colorbar(im, ax=ax)
        _save_fig_no_title(fig, dirs["fig_appendix_attr"] / "attribute_low_high_difference_heatmap")
        png, pdf = _save_fig(fig, dirs["fig_appendix_attr"] / "attribute_low_high_difference_heatmap")
        fig_idx.append(
            {
                "figure_id": "Attr4",
                "title": "Low vs High Attribute Difference",
                "placement": "appendix",
                "theoretical_question": "Conflict-conditioned attribute reshaping",
                "png": str(png),
                "pdf": str(pdf),
                "csv": str(dirs["csv"] / "attribute_low_high_diff.csv"),
                "status": "generated",
            }
        )

        # weak/strong difference
        merge = subject_df[["subject_id", "scenario_group", "experiment_mode", "prior_group_fixed"]].drop_duplicates()
        t2 = t.merge(merge, on=["subject_id", "scenario_group", "experiment_mode"], how="left")
        rows = []
        for _, r in t2.iterrows():
            for a in ATTRS:
                wv = r[f"W_t_h_{a}"]
                w0 = r[f"W0_h_{a}"]
                if np.isfinite(wv) and np.isfinite(w0):
                    rows.append(
                        {
                            "prior_group_fixed": r["prior_group_fixed"],
                            "experiment_mode": r["experiment_mode"],
                            "attribute": a,
                            "attention_shift_abs": abs(float(wv) - float(w0)),
                        }
                    )
        wdf = pd.DataFrame(rows)
        if not wdf.empty:
            weak = wdf[wdf["prior_group_fixed"] == "weak_prior"].groupby(["experiment_mode", "attribute"])["attention_shift_abs"].mean()
            strong = wdf[wdf["prior_group_fixed"] == "strong_prior"].groupby(["experiment_mode", "attribute"])["attention_shift_abs"].mean()
            diff = (strong - weak).reset_index(name="diff_strong_minus_weak")
            _save_csv(diff, dirs["csv"] / "attribute_weak_strong_diff.csv")
            piv = diff.pivot(index="experiment_mode", columns="attribute", values="diff_strong_minus_weak")
            fig, ax = plt.subplots(figsize=(8, 4.5))
            im = ax.imshow(piv.to_numpy(dtype=float), cmap="coolwarm")
            ax.set_xticks(range(len(piv.columns)))
            ax.set_xticklabels([_short_label(c, "attribute") for c in piv.columns], rotation=0, ha="center")
            ax.set_yticks(range(len(piv.index)))
            ax.set_yticklabels([_short_label(i, "mode") for i in piv.index])
            ax.set_title("Weak vs Strong Attribute Difference Heatmap")
            fig.colorbar(im, ax=ax)
            _save_fig_no_title(fig, dirs["fig_appendix_attr"] / "attribute_weak_strong_difference_heatmap")
            png, pdf = _save_fig(fig, dirs["fig_appendix_attr"] / "attribute_weak_strong_difference_heatmap")
            fig_idx.append(
                {
                    "figure_id": "Attr5",
                    "title": "Weak vs Strong Attribute Difference",
                    "placement": "appendix",
                    "theoretical_question": "Prior-conditioned attribute reshaping",
                    "png": str(png),
                    "pdf": str(pdf),
                    "csv": str(dirs["csv"] / "attribute_weak_strong_diff.csv"),
                    "status": "generated",
                }
            )
    else:
        missing_notes.append(
            "Missing attribute-level fields: need W_t_h_<attr>, W0_h_<attr>, A_t_ai_<attr> in trajectory logs."
        )

    # option-level
    opt_cols = [f"P_t_h_{o}" for o in OPTIONS]
    need_opt = {"subject_id", "round_t", "scenario_group", "experiment_mode"} | set(opt_cols)
    if not traj_all.empty and need_opt.issubset(set(traj_all.columns)):
        t = traj_all.copy()
        for c in opt_cols:
            t[c] = pd.to_numeric(t[c], errors="coerce")
        # option preference trajectories
        rows = []
        for o in OPTIONS:
            g = (
                t.groupby(["scenario_group", "experiment_mode", "round_t"], dropna=False)[f"P_t_h_{o}"]
                .mean()
                .reset_index(name="mean_preference")
            )
            g["option"] = o
            rows.append(g)
        pref = pd.concat(rows, ignore_index=True)
        _save_csv(pref, dirs["csv"] / "option_preference_trajectories.csv")
        fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)
        for ax, s in zip(axes, SCENARIO_ORDER):
            ds = pref[pref["scenario_group"] == s]
            for mode in MODE_ORDER:
                color = _get_color(mode, "mode")
                dm = ds[(ds["experiment_mode"] == mode) & (ds["option"] == "Option_A")]
                if dm.empty:
                    continue
                ax.plot(dm["round_t"], dm["mean_preference"], color=color, label=_short_label(mode, "mode"))
            ax.set_title(f"{_short_label(s, 'scenario')} | {_short_label('Option_A', 'option')}")
            _label_metric_axis(ax, "round_t", "mean preference")
            ax.grid(alpha=0.2, linestyle="--")
        axes[1].legend(fontsize=10)
        png, pdf = _save_fig(fig, dirs["fig_appendix_opt"] / "option_preference_trajectory")
        fig_idx.append(
            {
                "figure_id": "Opt1",
                "title": "Option Preference Trajectory",
                "placement": "appendix",
                "theoretical_question": "Option-level dynamic competition",
                "png": str(png),
                "pdf": str(pdf),
                "csv": str(dirs["csv"] / "option_preference_trajectories.csv"),
                "status": "generated",
            }
        )

        # rank shift + top1 share
        final_round = t.sort_values(["scenario_group", "experiment_mode", "subject_id", "round_t"]).groupby(["scenario_group", "experiment_mode", "subject_id"], as_index=False).tail(1)
        rank_rows = []
        for _, r in final_round.iterrows():
            vals = {o: float(r[f"P_t_h_{o}"]) for o in OPTIONS}
            ordered = sorted(vals.items(), key=lambda kv: kv[1], reverse=True)
            for rank, (opt, val) in enumerate(ordered, start=1):
                rank_rows.append(
                    {
                        "scenario_group": r["scenario_group"],
                        "experiment_mode": r["experiment_mode"],
                        "subject_id": int(r["subject_id"]),
                        "option": opt,
                        "rank": rank,
                        "value": val,
                    }
                )
        rdf = pd.DataFrame(rank_rows)
        _save_csv(rdf, dirs["csv"] / "option_rank_shift_data.csv")
        share = rdf[rdf["rank"] == 1].groupby(["scenario_group", "experiment_mode", "option"]).size().reset_index(name="count")
        share["share"] = share.groupby(["scenario_group", "experiment_mode"])["count"].transform(lambda s: s / s.sum())
        _save_csv(share, dirs["csv"] / "final_top1_choice_share.csv")
        fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
        for ax, s in zip(axes, SCENARIO_ORDER):
            ds = share[share["scenario_group"] == s]
            x = np.arange(len(MODE_ORDER))
            width = 0.24
            for i, opt in enumerate(OPTIONS):
                ys = []
                for m in MODE_ORDER:
                    rr = ds[(ds["experiment_mode"] == m) & (ds["option"] == opt)]
                    ys.append(float(rr["share"].iloc[0]) if not rr.empty else 0.0)
                ax.bar(
                    x + (i - 1) * width,
                    ys,
                    width=width,
                    label=_short_label(opt, "option"),
                    color=_get_color(opt, "option"),
                    edgecolor=_get_color(opt, "option"),
                    alpha=1.0,
                )
            ax.set_xticks(x)
            ax.set_xticklabels([_short_label(m, "mode") for m in MODE_ORDER], rotation=0, ha="center")
            ax.set_title(_short_label(s, "scenario"))
            ax.set_ylabel("Top1 Share")
        axes[1].legend()
        png, pdf = _save_fig(fig, dirs["fig_appendix_opt"] / "option_rank_shift_plot")
        fig_idx.append(
            {
                "figure_id": "Opt2",
                "title": "Option Rank Shift / Top1 Share",
                "placement": "appendix",
                "theoretical_question": "Final option ranking and selection share",
                "png": str(png),
                "pdf": str(pdf),
                "csv": str(dirs["csv"] / "option_rank_shift_data.csv"),
                "status": "generated",
            }
        )
    else:
        missing_notes.append("Missing option-level fields: need P_t_h_Option_A/B/C + round_t + subject_id.")


def _write_figure_plan(path: Path) -> None:
    lines = [
        "# Figure Plan",
        "",
        "| figure_id | title | plot_type | data_fields | placement | theoretical_purpose |",
        "|---|---|---|---|---|---|",
        "| Figure4A | Mechanism Isolation (point) | point plot + 95% CI | attention_shift, evaluation_revision, scenario_group, experiment_mode | main_text | Verify pathway isolation validity |",
        "| Figure5A | Judgment Outcomes (point) | point plot + 95% CI | decision_round, preference_margin, scenario_group, experiment_mode | main_text | Identify pathway driving convergence and clarity |",
        "| Figure6A-D | Dynamic Trajectories | cell-wise representative grid / average ribbon / margin lines / threshold crossing | round_t, P_t_h_Option_*, max_preference_current, decision_round | trajectories | Show temporal judgment formation dynamics |",
        "| Figure7 | Conflict Moderation | interaction point plots | scenario_group, experiment_mode, core metrics | moderation | Test conflict amplification of reshaping |",
        "| Figure8 | Prior Moderation | interaction point plots | prior_group_fixed, scenario_group, experiment_mode, outcomes | moderation | Test fixed-prior boundary effects |",
        "| Figure9 | Confidence Gate | point plots | Q_t_ai-derived metrics | confidence | Test confidence-gated mechanism |",
        "| Figure4/5/6C/6D/7/8/9 alt | Upgraded Alternatives | matrix / dumbbell / heatmap / slope / radar / bubble | same fields as paired original figures | main_text/moderation/trajectories/confidence | Provide higher-impact visual alternatives while preserving original figures |",
        "| FigureA1-A6 | Appendix Diagnostics | dashboard/distribution/heatmap/scatter(pooled + mechanism-valid)/forest | core + confidence + trajectory derived | appendix/diagnostics | Robustness and diagnostics |",
        "",
        "Notes:",
        "- Color mapping is globally unified via MODE_COLORS / SCENARIO_COLORS / PRIOR_COLORS / OPTION_COLORS / ATTRIBUTE_COLORS.",
        "- `final_alignment_to_ai` analyses exclude `human_only` by default.",
        "- Distribution figures use safe violin fallback for empty/single/zero-variance groups.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_interpretations(path: Path) -> None:
    lines = [
        "# Figure Interpretations",
        "",
        "## Figure 4",
        "The attention pathway and evaluation pathway are cleanly separable in this design. `attention_only` and `full_ai` should primarily move `attention_shift`, while `evaluation_only` and `full_ai` should primarily move `evaluation_revision`. This is direct evidence that the mechanism isolation works as intended, rather than a generic treatment effect.",
        "",
        "## Figure 5",
        "`attention_only` can alter where attention is allocated, but it does not necessarily accelerate convergence. `evaluation_only` is expected to lower `decision_round` and raise `preference_margin`, indicating faster judgment formation and clearer option differentiation. This supports the claim that the evaluation path is the primary driver of convergence and preference clarity.",
        "",
        "## Figure 6",
        "Trajectory evidence is based on cell-wise representative selection (`scenario_group x experiment_mode x prior_group_fixed`) with trajectory-availability checks, plus average and multi-subject robustness plots. Human-only trajectories tend to show longer fluctuation and slower stabilization, while evaluation-driven modes tend to widen margin faster. `full_ai` is interpreted as dynamic coupling of attention and evaluation pathways, not automatically superior to `evaluation_only`.",
        "",
        "## Figure 7",
        "High conflict tends to increase pressure for attention/evaluation restructuring while also making stabilization harder. This means conflict can amplify reshaping signals and convergence resistance at the same time. The moderation pattern should be read as conditional mechanism amplification, not a simple global performance gain.",
        "",
        "## Figure 8",
        "Prior strength is treated as a subject-level boundary condition through `prior_group_fixed`, kept constant across low/high conflict for the same subject. Strong-prior subjects tend to converge faster, while weak-prior subjects tend to move more toward AI reference. The result implies prior strength changes the form of AI influence rather than a binary affected/unaffected split.",
        "",
        "## Figure 9",
        "`Q_AI(t)` is interpreted as a confidence gate variable. Higher confidence increases confidence-weighted attention pull, while lower confidence raises the uncertainty component. This figure should be read as mechanism-level gating evidence rather than descriptive confidence reporting alone.",
        "",
        "## Cross-Figure Note",
        "`final_alignment_to_ai` can show ceiling tendency in some cells, so it is better used as evidence of overall AI-referential convergence than as the sole mechanism discriminator. In this pipeline, alignment-based plots and diagnostics exclude `human_only` to avoid invalid interpretation.",
        "",
        "## Diagnostic Note",
        "Scatter diagnostics include both pooled and mechanism-valid subset versions to avoid over-interpreting pooled correlations that mix irrelevant intervention pathways.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_missing_fields(path: Path, notes: list[str]) -> None:
    if notes:
        lines = ["# Missing Fields / Skipped Items", ""] + [f"- {n}" for n in notes]
    else:
        lines = ["# Missing Fields / Skipped Items", "", "- None."]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_run_summary(
    path: Path,
    fig_idx: pd.DataFrame,
    tables: list[str],
    csvs: list[str],
    skipped: list[str],
    missing_notes: list[str],
    prior_50_50: bool,
    completeness: bool,
    table1_df: pd.DataFrame | None = None,
    fig6_info: dict[str, Any] | None = None,
) -> None:
    generated_figs = fig_idx[fig_idx["status"] == "generated"]["figure_id"].tolist() if not fig_idx.empty else []
    try:
        current_text = Path(__file__).read_text(encoding="utf-8")
    except Exception:
        current_text = ""
    mode_colors_used = "MODE_COLORS = {" in current_text and "_get_color(" in current_text
    scenario_colors_used = "SCENARIO_COLORS = {" in current_text and "_get_color(" in current_text
    prior_colors_used = "PRIOR_COLORS = {" in current_text and "_get_color(" in current_text
    has_inline_colors_list = re.search(r"^\s*colors\s*=\s*\[", current_text, flags=re.MULTILINE) is not None
    has_mode_zip_literal = re.search(r"^\s*for\s+.+zip\(MODE_ORDER,\s*\[", current_text, flags=re.MULTILINE) is not None
    legacy_inline_removed = not (has_inline_colors_list or has_mode_zip_literal)
    lines = ["# Run Summary", ""]
    lines.append("## 1) Generated Figures")
    if generated_figs:
        for f in generated_figs:
            lines.append(f"- {f}")
    else:
        lines.append("- None")
    lines.append("")
    lines.append("## 2) Generated Tables")
    for t in tables:
        lines.append(f"- {t}")
    lines.append("")
    lines.append("## 3) Generated CSV (key)")
    for c in csvs:
        lines.append(f"- {c}")
    lines.append("")
    lines.append("## 4) Skipped Figures and Reasons")
    if skipped:
        for s in skipped:
            lines.append(f"- {s}")
    else:
        lines.append("- None")
    lines.append("")
    lines.append("## 5) Missing Fields")
    if missing_notes:
        for n in missing_notes:
            lines.append(f"- {n}")
    else:
        lines.append("- None")
    lines.append("")
    lines.append(f"## 6) Fixed Prior 50/50 Check: {'PASS' if prior_50_50 else 'FAIL'}")
    lines.append(f"## 7) 8-condition Completeness Check: {'PASS' if completeness else 'FAIL'}")
    lines.append("")
    lines.append("## 7.1) Color Mapping Consistency")
    lines.append(f"- MODE_COLORS used globally: {'YES' if mode_colors_used else 'NO'}")
    lines.append(f"- SCENARIO_COLORS used globally: {'YES' if scenario_colors_used else 'NO'}")
    lines.append(f"- PRIOR_COLORS used globally: {'YES' if prior_colors_used else 'NO'}")
    lines.append(f"- Legacy inline color lists removed: {'YES' if legacy_inline_removed else 'NO'}")
    if COLOR_FALLBACK_WARNINGS:
        lines.append("- Unknown categories fallback to gray were triggered:")
        for w in COLOR_FALLBACK_WARNINGS:
            lines.append(f"  - {w}")
    lines.append("")
    lines.append("## 7.2) Table 1 Statistical Test")
    if table1_df is not None and not table1_df.empty:
        major_test = table1_df["test_type"].mode().iloc[0] if table1_df["test_type"].notna().any() else "unknown"
        mean_ratio = float(pd.to_numeric(table1_df["paired_subject_ratio"], errors="coerce").mean())
        mean_pairs = float(pd.to_numeric(table1_df["n_pairs"], errors="coerce").mean())
        lines.append(f"- predominant_test_type: {major_test}")
        lines.append(f"- mean_n_pairs: {mean_pairs:.2f}")
        lines.append(f"- mean_paired_subject_ratio: {mean_ratio:.3f}")
        if major_test == "paired_t":
            lines.append(
                "- Table 1 used paired t-tests because low/high conflict shared matched subject IDs for most indicators."
            )
        elif major_test in {"welch_independent_t", "independent_t_fallback"}:
            lines.append(
                "- Table 1 used Welch/independent tests because low/high conflict did not share sufficient matched subject IDs."
            )
        else:
            lines.append("- Table 1 test type is mixed or insufficient across indicators; see table notes.")
    else:
        lines.append("- Table 1 not available.")
    lines.append("")
    lines.append("## 7.3) Figure 6A Cell Coverage")
    if fig6_info:
        lines.append(f"- selected_cells: {fig6_info.get('selected_cells', 'NA')}")
        lines.append(f"- total_cells: {fig6_info.get('total_cells', 'NA')}")
        lines.append(f"- empty_cells: {fig6_info.get('empty_cells', 'NA')}")
    else:
        lines.append("- Figure 6 summary not available.")
    lines.append("")
    lines.append("## 7.4) Violin Zero-variance / Sparse Groups")
    if VIOLIN_WARNINGS:
        for w in sorted(set(VIOLIN_WARNINGS)):
            lines.append(f"- {w}")
    else:
        lines.append("- None.")
    lines.append("")
    lines.append("## 7.5) Alignment Handling")
    lines.append("- final_alignment_to_ai excludes human_only in Table 3, regression outcome, diagnostics, heatmaps, and effect-size comparisons.")
    lines.append("")
    lines.append("## 7.6) Scatter Diagnostics")
    lines.append("- Both pooled diagnostic and mechanism-valid subset figures/CSVs are generated.")
    lines.append("")
    lines.append("## 8) Recommended Main-text Figures")
    lines.append("- Figure4A, Figure5A, Figure6A-D, Figure7, Figure8, Figure9")
    lines.append("")
    lines.append("## 9) Recommended Appendix Figures")
    lines.append("- Figure4B, Figure5B, FigureA1-A6, trajectory spaghetti, attribute/option diagnostics")
    lines.append("")
    lines.append("## 10) Figures Currently Not Recommended")
    lines.append("- Any figure marked skipped in `csv/figure_index.csv`.")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Extended v3 vis analysis for 50-50 engineer-way outputs.")
    parser.add_argument("--input-root", type=str, default="outputs/50-50-engineer-way")
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs/50-50-engineer-way/vis_analysis_extended_v3",
    )
    parser.add_argument(
        "--prior-label-csv",
        type=str,
        default="data_source/Wellbeing_balanced_100_threshold_0p3095_prior_labels_seq_1_100.csv",
    )
    parser.add_argument(
        "--prior-group-col",
        type=str,
        default="prior_group_fixed",
        help="Main prior grouping column (default: prior_group_fixed).",
    )
    args = parser.parse_args()

    root = Path(args.input_root)
    dirs = _ensure_dirs(Path(args.output_dir))
    missing_notes: list[str] = []

    runs, warnings = _load_runs(root)
    run_info = pd.DataFrame(
        [
            {
                "folder": str(r.folder),
                "scenario_group": r.scenario_group,
                "experiment_mode": r.experiment_mode,
                "scenario_name": r.scenario_name,
                "feedback_mode": r.feedback_mode,
                "uncertainty_mode": r.uncertainty_mode,
                "subjects": int(pd.to_numeric(r.final_df.get("subject_id"), errors="coerce").dropna().nunique()) if not r.final_df.empty else 0,
                "has_final_results": not r.final_df.empty,
                "has_mechanism_metrics": not r.mech_df.empty,
                "has_trajectory_logs": not r.traj_df.empty,
                "has_ai_logs": not r.ai_df.empty,
            }
            for r in runs
        ]
    )
    _save_csv(run_info, dirs["csv"] / "selected_runs_summary.csv")

    subject_df = _build_subject_level_extended(runs)
    if subject_df.empty:
        raise SystemExit("No subject-level data built from input runs.")

    prior_path = Path(args.prior_label_csv)
    fixed_prior_ok = False
    if prior_path.exists():
        fixed = _load_fixed_prior_labels(prior_path)
        subject_df = _apply_fixed_prior(subject_df, fixed)
        fixed_prior_ok = "prior_group_fixed" in subject_df.columns and subject_df["prior_group_fixed"].notna().any()
    else:
        missing_notes.append(f"Fixed prior CSV missing: {prior_path}")
        subject_df["prior_group_fixed"] = np.nan
        subject_df["prior_certainty_score_baseline"] = np.nan
        subject_df["prior_group_scenario"] = subject_df.get("prior_group", np.nan)
        subject_df["prior_certainty_score_scenario"] = subject_df.get("prior_certainty_score", np.nan)

    selected_col = str(args.prior_group_col).strip()
    if selected_col and selected_col in subject_df.columns:
        if selected_col != "prior_group_fixed":
            subject_df["prior_group_fixed_original"] = subject_df.get("prior_group_fixed", np.nan)
            subject_df["prior_group_fixed"] = subject_df[selected_col]
    else:
        missing_notes.append(f"Configured prior_group_col '{selected_col}' not found; fallback to prior_group_fixed.")

    # Keep required columns
    required_cols = [
        "subject_id",
        "scenario_group",
        "experiment_mode",
        "scenario_name",
        "feedback_mode",
        "uncertainty_mode",
        "source_folder",
        "prior_group_fixed",
        "prior_certainty_score_baseline",
        "prior_group_scenario",
        "prior_certainty_score_scenario",
        "attention_shift",
        "evaluation_revision",
        "decision_round",
        "preference_margin",
        "final_alignment_to_ai",
        "decision_stability",
        "max_preference",
        "final_choice",
        "mean_ai_confidence",
        "confidence_volatility",
        "confidence_final",
        "confidence_weighted_attention_pull",
        "confidence_uncertainty_component",
        "mean_uncertainty",
        "mean_sigma_noise",
        "confidence_uncertainty_relation",
    ]
    for c in required_cols:
        if c not in subject_df.columns:
            subject_df[c] = np.nan
            missing_notes.append(f"Subject-level field missing and filled as NaN: {c}")
    subject_df = subject_df[required_cols].copy()

    _save_csv(subject_df, dirs["csv"] / "main_results_subject_level_extended_v3.csv")
    _save_csv(
        _summary_with_metrics(subject_df, ["scenario_group", "experiment_mode", "prior_group_fixed"], CORE_METRICS),
        dirs["csv"] / "main_results_summary_extended_v3.csv",
    )
    _save_csv(
        _summary_with_metrics(subject_df, ["scenario_group", "experiment_mode", "prior_group_fixed"], ["attention_shift", "evaluation_revision"]),
        dirs["csv"] / "mechanism_isolation_summary.csv",
    )
    _save_csv(
        _summary_with_metrics(subject_df, ["scenario_group", "experiment_mode", "prior_group_fixed"], ["decision_round", "preference_margin", "final_alignment_to_ai"]),
        dirs["csv"] / "judgment_outcome_summary.csv",
    )
    _save_csv(
        _summary_with_metrics(subject_df, ["scenario_group", "experiment_mode", "prior_group_fixed"], ["decision_round", "preference_margin", "final_alignment_to_ai"]),
        dirs["csv"] / "prior_moderation_summary.csv",
    )
    _save_csv(
        _summary_with_metrics(subject_df, ["scenario_group", "experiment_mode"], ["attention_shift", "evaluation_revision", "decision_round", "preference_margin"]),
        dirs["csv"] / "conflict_moderation_summary.csv",
    )
    _save_csv(
        _summary_with_metrics(subject_df, ["scenario_group", "experiment_mode", "prior_group_fixed"], [c for c in CONF_METRICS if c in subject_df.columns]),
        dirs["csv"] / "confidence_metrics_summary.csv",
    )

    # Tables
    table1_df = _table1_manipulation(subject_df, dirs["tables"] / "table1_manipulation_check.csv")
    reg_df = _regression_ready(subject_df, dirs["csv"] / "regression_ready_data.csv")
    _table2_regression(reg_df, dirs["tables"] / "table2_regression_summary.csv", dirs["report"] / "table2_regression_note.md")
    table3 = _table3_alignment(subject_df, dirs["tables"] / "table3_final_alignment_to_ai.csv")
    table4 = _table4_prior(subject_df, dirs["tables"] / "table4_fixed_prior_group_composition.csv")
    _save_csv(table3, dirs["tables"] / "table_alignment_to_ai.csv")
    _save_csv(table4, dirs["tables"] / "table_prior_group_composition.csv")
    _save_csv(table1_df, dirs["csv"] / "manipulation_check_conflict.csv")

    # Figures
    fig_idx_rows: list[dict[str, Any]] = []
    _figure4(subject_df, dirs, fig_idx_rows)
    _figure5(subject_df, dirs, fig_idx_rows)
    traj_all = _prepare_traj_all(runs)
    ai_all = pd.concat([r.ai_df for r in runs if not r.ai_df.empty], ignore_index=True) if any(not r.ai_df.empty for r in runs) else pd.DataFrame()
    threshold = 0.85
    for run in runs:
        try:
            if "decision_threshold" in run.config:
                threshold = float(run.config.get("decision_threshold"))
                break
        except Exception:
            continue
    fig6_info = _figure6(traj_all, subject_df, dirs, fig_idx_rows, missing_notes, decision_threshold=threshold)
    _figure7(subject_df, dirs, fig_idx_rows)
    _figure8(subject_df, dirs, fig_idx_rows, missing_notes)
    _figure9(subject_df, dirs, fig_idx_rows, missing_notes)
    _appendix_dashboards(subject_df, dirs, fig_idx_rows)
    _heatmaps(subject_df, dirs, fig_idx_rows)
    _diagnostics(subject_df, dirs, fig_idx_rows)
    _effect_size_forest(subject_df, dirs, fig_idx_rows)
    _attribute_option_figures(traj_all, subject_df, dirs, fig_idx_rows, missing_notes)

    # Reports
    _write_code_logic_audit(dirs["report"] / "code_logic_audit.md", Path(".").resolve())
    completeness_ok, prior_50_50_ok = _data_quality_report(
        dirs["report"] / "data_quality_check.md",
        run_info,
        warnings,
        subject_df,
        traj_all,
        ai_all,
        missing_notes,
    )
    _write_figure_plan(dirs["report"] / "figure_plan.md")
    _write_interpretations(dirs["report"] / "figure_interpretations.md")
    _write_missing_fields(dirs["report"] / "missing_fields.md", missing_notes)
    (dirs["report"] / "prior_group_column_used.md").write_text(
        f"prior_group_col={args.prior_group_col}\nfixed_prior_label_loaded={'YES' if fixed_prior_ok else 'NO'}\n",
        encoding="utf-8",
    )

    fig_idx = pd.DataFrame(fig_idx_rows)
    _save_csv(fig_idx, dirs["csv"] / "figure_index.csv")
    skipped = []
    if not fig_idx.empty:
        skipped = [
            f"{r['figure_id']}: {r.get('title', '')}"
            for _, r in fig_idx[fig_idx["status"] != "generated"].iterrows()
        ]
    _write_run_summary(
        dirs["report"] / "run_summary.md",
        fig_idx,
        tables=[
            "table1_manipulation_check.csv",
            "table2_regression_summary.csv",
            "table3_final_alignment_to_ai.csv",
            "table4_fixed_prior_group_composition.csv",
        ],
        csvs=[
            "main_results_subject_level_extended_v3.csv",
            "main_results_summary_extended_v3.csv",
            "regression_ready_data.csv",
            "figure_index.csv",
        ],
        skipped=skipped,
        missing_notes=missing_notes,
        prior_50_50=prior_50_50_ok,
        completeness=completeness_ok,
        table1_df=table1_df,
        fig6_info=fig6_info,
    )

    print("Extended vis analysis v3 completed.")
    print(f"Output root: {dirs['root']}")
    print(f"Report: {dirs['report'] / 'run_summary.md'}")
    print(f"Figure index: {dirs['csv'] / 'figure_index.csv'}")


if __name__ == "__main__":
    main()

