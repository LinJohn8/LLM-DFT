from __future__ import annotations

import argparse
import ast
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


SCENARIO_ORDER = ["low_conflict", "high_conflict"]
MODE_ORDER = ["human_only", "attention_only", "evaluation_only", "full_ai"]
PRIOR_ORDER = ["weak_prior", "strong_prior"]
CORE_METRICS = [
    "attention_shift",
    "evaluation_revision",
    "decision_round",
    "preference_margin",
    "final_alignment_to_ai",
]
CONFIDENCE_METRICS = [
    "mean_ai_confidence",
    "confidence_volatility",
    "confidence_weighted_attention_pull",
    "confidence_uncertainty_component",
]
ATTRS = ["health", "social", "achievement", "emotion", "resource"]
OPTIONS = ["Option_A", "Option_B", "Option_C"]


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
    warnings: list[str]


def _safe_read_csv(path: Path) -> pd.DataFrame:
    try:
        return pd.read_csv(path)
    except Exception:
        return pd.DataFrame()


def _safe_literal_array(value: Any) -> np.ndarray | None:
    if isinstance(value, (list, tuple, np.ndarray)):
        arr = np.asarray(value, dtype=float)
        return arr
    if not isinstance(value, str):
        return None
    text = value.strip()
    if not text:
        return None
    try:
        parsed = ast.literal_eval(text)
        arr = np.asarray(parsed, dtype=float)
        return arr
    except Exception:
        return None


def _ci95(mean: pd.Series, std: pd.Series, n: pd.Series) -> tuple[pd.Series, pd.Series]:
    se = std / np.sqrt(n.clip(lower=1))
    ci = 1.96 * se.fillna(0.0)
    return mean - ci, mean + ci


def _infer_from_folder_name(folder_name: str) -> tuple[str, str]:
    text = folder_name.lower()
    scenario = "high_conflict" if "high_conflict" in text or "-high-" in text else "low_conflict"
    mode = "full_ai"
    for m in MODE_ORDER:
        if m in text:
            mode = m
            break
    return scenario, mode


def _load_config_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _ensure_dirs(base: Path) -> dict[str, Path]:
    dirs = {
        "root": base,
        "csv": base / "csv",
        "fig_main": base / "figures" / "main_text",
        "fig_appendix": base / "figures" / "appendix",
        "fig_diag": base / "figures" / "diagnostics",
        "fig_diag_scatter": base / "figures" / "diagnostics" / "scatter",
        "fig_traj": base / "figures" / "trajectories",
        "fig_conf": base / "figures" / "confidence",
        "fig_mod": base / "figures" / "moderation",
        "fig_appendix_dist": base / "figures" / "appendix" / "distributions",
        "fig_appendix_attr": base / "figures" / "appendix" / "attributes",
        "fig_appendix_opt": base / "figures" / "appendix" / "options",
        "tables": base / "tables",
        "report": base / "report",
    }
    for p in dirs.values():
        p.mkdir(parents=True, exist_ok=True)
    return dirs


def _save_figure(fig: plt.Figure, stem_path: Path) -> tuple[Path, Path]:
    png = stem_path.with_suffix(".png")
    pdf = stem_path.with_suffix(".pdf")
    fig.savefig(png, dpi=300, bbox_inches="tight")
    fig.savefig(pdf, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return png, pdf


def _bar_with_ci(ax, df: pd.DataFrame, x_col: str, hue_col: str, y_col: str, title: str, ylabel: str) -> pd.DataFrame:
    grp = (
        df.groupby([x_col, hue_col], dropna=False)[y_col]
        .agg(["mean", "std", "count"])
        .reset_index()
        .rename(columns={"count": "n"})
    )
    grp["ci_low"], grp["ci_high"] = _ci95(grp["mean"], grp["std"], grp["n"])
    x_order = [v for v in MODE_ORDER if v in set(grp[x_col])]
    if x_col == "scenario_group":
        x_order = [v for v in SCENARIO_ORDER if v in set(grp[x_col])]
    hue_order = SCENARIO_ORDER if hue_col == "scenario_group" else MODE_ORDER if hue_col == "experiment_mode" else PRIOR_ORDER
    hue_order = [v for v in hue_order if v in set(grp[hue_col])]
    x = np.arange(len(x_order))
    width = 0.8 / max(1, len(hue_order))
    colors = ["#4C78A8", "#F58518", "#54A24B", "#B279A2", "#E45756", "#72B7B2"]

    for i, h in enumerate(hue_order):
        ys = []
        err = []
        for xv in x_order:
            sel = grp[(grp[x_col] == xv) & (grp[hue_col] == h)]
            if sel.empty:
                ys.append(np.nan)
                err.append(0.0)
            else:
                ys.append(float(sel["mean"].iloc[0]))
                err.append(float(sel["ci_high"].iloc[0] - sel["mean"].iloc[0]))
        offset = (i - (len(hue_order) - 1) / 2.0) * width
        ax.bar(x + offset, ys, width=width, yerr=err, capsize=3, alpha=0.9, color=colors[i % len(colors)], label=h)
    ax.set_xticks(x)
    ax.set_xticklabels(x_order, rotation=20, ha="right")
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", linestyle="--", alpha=0.25)
    return grp


def _load_runs(root: Path) -> tuple[list[RunData], list[str]]:
    warnings: list[str] = []
    runs: list[RunData] = []
    candidates = []
    for p in root.iterdir():
        if not p.is_dir():
            continue
        name = p.name.lower()
        if name.startswith("output"):
            candidates.append(p)
    for folder in sorted(candidates):
        scenario, mode = _infer_from_folder_name(folder.name)
        final_path = folder / "final_results" / "final_results.csv"
        mech_path = folder / "analysis" / "mechanism_metrics.csv"
        traj_path = folder / "trajectory_logs" / "trajectory_logs.csv"
        ai_path = folder / "ai_logs" / "ai_logs.csv"
        cfg_path = folder / "config_used.json"
        missing = [str(p.relative_to(folder)) for p in [final_path, mech_path, traj_path, ai_path, cfg_path] if not p.exists()]
        if missing:
            warnings.append(f"{folder.name}: missing {', '.join(missing)}")
        cfg_payload = _load_config_json(cfg_path)
        cfg = cfg_payload.get("config", {}) if isinstance(cfg_payload, dict) else {}
        scenario_name = str(cfg.get("scenario_name", "wellbeing_high_conflict" if scenario == "high_conflict" else "wellbeing_default"))
        feedback_mode = str(cfg.get("feedback_mode", ""))
        uncertainty_mode = str(cfg.get("uncertainty_mode", ""))
        runs.append(
            RunData(
                folder=folder,
                scenario_group=scenario,
                experiment_mode=mode,
                scenario_name=scenario_name,
                feedback_mode=feedback_mode,
                uncertainty_mode=uncertainty_mode,
                final_df=_safe_read_csv(final_path) if final_path.exists() else pd.DataFrame(),
                mech_df=_safe_read_csv(mech_path) if mech_path.exists() else pd.DataFrame(),
                traj_df=_safe_read_csv(traj_path) if traj_path.exists() else pd.DataFrame(),
                ai_df=_safe_read_csv(ai_path) if ai_path.exists() else pd.DataFrame(),
                config=cfg,
                warnings=[],
            )
        )
    return runs, warnings


def _build_subject_level_extended(runs: list[RunData]) -> pd.DataFrame:
    rows: list[pd.DataFrame] = []
    for run in runs:
        ids = set()
        for df in [run.final_df, run.mech_df, run.ai_df, run.traj_df]:
            if "subject_id" in df.columns:
                ids.update(pd.to_numeric(df["subject_id"], errors="coerce").dropna().astype(int).tolist())
        if not ids:
            continue
        base = pd.DataFrame({"subject_id": sorted(ids)})
        if not run.final_df.empty:
            f = run.final_df.copy()
            f["subject_id"] = pd.to_numeric(f["subject_id"], errors="coerce")
            f = f.dropna(subset=["subject_id"]).copy()
            f["subject_id"] = f["subject_id"].astype(int)
            keep = ["subject_id", "decision_round", "final_choice", "max_preference", "prior_group", "prior_certainty_score"]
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
            ]
            for c in keep:
                if c not in m.columns:
                    m[c] = np.nan
            m = m[keep].drop_duplicates("subject_id", keep="last")
            base = base.merge(m, on="subject_id", how="left")

        conf = _subject_confidence_metrics(run.ai_df, run.traj_df)
        if not conf.empty:
            base = base.merge(conf, on="subject_id", how="left")

        base["scenario_group"] = run.scenario_group
        base["experiment_mode"] = run.experiment_mode
        base["scenario_name"] = run.scenario_name
        base["feedback_mode"] = run.feedback_mode
        base["uncertainty_mode"] = run.uncertainty_mode
        base["source_folder"] = str(run.folder)
        rows.append(base)

    if not rows:
        return pd.DataFrame()
    out = pd.concat(rows, ignore_index=True)
    return out


def _subject_confidence_metrics(ai_df: pd.DataFrame, traj_df: pd.DataFrame) -> pd.DataFrame:
    cols = [
        "subject_id",
        "mean_ai_confidence",
        "confidence_volatility",
        "confidence_final",
        "confidence_uncertainty_component",
        "confidence_weighted_attention_pull",
    ]
    if ai_df.empty and traj_df.empty:
        return pd.DataFrame(columns=cols)

    source = traj_df if not traj_df.empty and "Q_t_ai" in traj_df.columns else ai_df
    if source.empty or "subject_id" not in source.columns or "Q_t_ai" not in source.columns:
        return pd.DataFrame(columns=cols)

    s = source.copy()
    s["subject_id"] = pd.to_numeric(s["subject_id"], errors="coerce")
    s["Q_t_ai"] = pd.to_numeric(s["Q_t_ai"], errors="coerce")
    if "round_t" in s.columns:
        s["round_t"] = pd.to_numeric(s["round_t"], errors="coerce")
    else:
        s["round_t"] = np.nan
    s = s.dropna(subset=["subject_id", "Q_t_ai"]).copy()
    if s.empty:
        return pd.DataFrame(columns=cols)
    s["subject_id"] = s["subject_id"].astype(int)

    g = s.groupby("subject_id", dropna=False)["Q_t_ai"]
    out = g.agg(["mean", "std"]).reset_index().rename(columns={"mean": "mean_ai_confidence", "std": "confidence_volatility"})
    out["confidence_volatility"] = out["confidence_volatility"].fillna(0.0)
    out["confidence_uncertainty_component"] = 1.0 - out["mean_ai_confidence"]
    s2 = s.sort_values(["subject_id", "round_t"], kind="stable")
    qf = s2.groupby("subject_id", dropna=False).tail(1)[["subject_id", "Q_t_ai"]].rename(columns={"Q_t_ai": "confidence_final"})
    out = out.merge(qf, on="subject_id", how="left")

    # confidence-weighted attention pull from trajectory logs if attribute vectors are available
    if not traj_df.empty:
        t = traj_df.copy()
        needed = [f"A_t_ai_{a}" for a in ATTRS] + [f"W_t_h_{a}" for a in ATTRS] + ["subject_id", "Q_t_ai"]
        if all(c in t.columns for c in needed):
            t["subject_id"] = pd.to_numeric(t["subject_id"], errors="coerce")
            t["Q_t_ai"] = pd.to_numeric(t["Q_t_ai"], errors="coerce")
            t = t.dropna(subset=["subject_id", "Q_t_ai"]).copy()
            t["subject_id"] = t["subject_id"].astype(int)
            for c in [f"A_t_ai_{a}" for a in ATTRS] + [f"W_t_h_{a}" for a in ATTRS]:
                t[c] = pd.to_numeric(t[c], errors="coerce")
            a_mat = t[[f"A_t_ai_{a}" for a in ATTRS]].to_numpy(dtype=float)
            w_mat = t[[f"W_t_h_{a}" for a in ATTRS]].to_numpy(dtype=float)
            diff_norm = np.linalg.norm(a_mat - w_mat, axis=1)
            t["confidence_weighted_attention_pull"] = t["Q_t_ai"] * diff_norm
            pull = (
                t.groupby("subject_id", dropna=False)["confidence_weighted_attention_pull"]
                .mean()
                .reset_index()
            )
            out = out.merge(pull, on="subject_id", how="left")
        else:
            out["confidence_weighted_attention_pull"] = np.nan
    else:
        out["confidence_weighted_attention_pull"] = np.nan
    return out[cols].copy()


def _load_fixed_prior_labels(prior_csv: Path) -> pd.DataFrame:
    df = pd.read_csv(prior_csv)
    if "subject_id" not in df.columns:
        raise ValueError("Fixed prior CSV must contain subject_id.")
    prior_col = "prior_group_fixed" if "prior_group_fixed" in df.columns else "prior_group" if "prior_group" in df.columns else None
    if prior_col is None:
        raise ValueError("Fixed prior CSV must contain prior_group_fixed or prior_group.")
    score_col = (
        "prior_certainty_score_baseline"
        if "prior_certainty_score_baseline" in df.columns
        else "prior_certainty_score"
        if "prior_certainty_score" in df.columns
        else None
    )
    out = pd.DataFrame()
    out["subject_id"] = pd.to_numeric(df["subject_id"], errors="coerce")
    out = out.dropna(subset=["subject_id"]).copy()
    out["subject_id"] = out["subject_id"].astype(int)
    out["prior_group_fixed"] = df.loc[out.index, prior_col].astype(str).str.strip().str.lower()
    if score_col:
        out["prior_certainty_score_baseline"] = pd.to_numeric(df.loc[out.index, score_col], errors="coerce")
    else:
        out["prior_certainty_score_baseline"] = np.nan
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


def _check_condition_completeness(run_info: pd.DataFrame) -> tuple[bool, list[str]]:
    expected = {(s, m) for s in SCENARIO_ORDER for m in MODE_ORDER}
    got = {(str(r["scenario_group"]), str(r["experiment_mode"])) for _, r in run_info.iterrows()}
    missing = sorted(list(expected - got))
    return len(missing) == 0, [f"{s} x {m}" for s, m in missing]


def _data_quality_markdown(
    report_path: Path,
    run_info: pd.DataFrame,
    warnings: list[str],
    subject_df: pd.DataFrame,
    fixed_prior_ok: bool,
    missing_fields_notes: list[str],
) -> None:
    def _df_text(df: pd.DataFrame) -> str:
        if df.empty:
            return "(empty)"
        return df.to_string(index=False)

    complete, missing = _check_condition_completeness(run_info)
    lines = ["# Data Quality Check", ""]
    lines.append("## Run Folders")
    lines.append("```text")
    lines.append(_df_text(run_info))
    lines.append("```")
    lines.append("")
    lines.append(f"- 8-condition completeness: {'PASS' if complete else 'FAIL'}")
    if missing:
        lines.append(f"- Missing conditions: {', '.join(missing)}")
    lines.append("")
    lines.append("## Subject Count Check")
    if "subjects" in run_info.columns:
        bad = run_info[run_info["subjects"] != 100]
        if bad.empty:
            lines.append("- PASS: all runs have 100 subjects.")
        else:
            lines.append("- FAIL: some runs do not have 100 subjects.")
            lines.append("```text")
            lines.append(_df_text(bad[["folder", "subjects"]]))
            lines.append("```")
    lines.append("")
    lines.append("## Fixed Prior Check")
    lines.append(f"- prior_group_fixed available: {'YES' if fixed_prior_ok else 'NO'}")
    if fixed_prior_ok:
        comp = (
            subject_df.groupby(["scenario_group", "experiment_mode", "prior_group_fixed"])
            .size()
            .reset_index(name="n")
        )
        lines.append("```text")
        lines.append(_df_text(comp))
        lines.append("```")
    else:
        lines.append("- Prior moderation figures/tables requiring fixed labels may be skipped.")
    lines.append("")
    lines.append("## Warnings")
    if warnings:
        for w in warnings:
            lines.append(f"- {w}")
    else:
        lines.append("- No warnings.")
    lines.append("")
    lines.append("## Missing Field Notes")
    if missing_fields_notes:
        for note in missing_fields_notes:
            lines.append(f"- {note}")
    else:
        lines.append("- No blocking field missing detected for core pipeline.")
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _summary_with_ci(df: pd.DataFrame, by: list[str], metrics: list[str]) -> pd.DataFrame:
    parts = []
    for metric in metrics:
        g = (
            df.groupby(by, dropna=False)[metric]
            .agg(["mean", "std", "median", "count"])
            .reset_index()
            .rename(columns={"mean": f"{metric}_mean", "std": f"{metric}_sd", "median": f"{metric}_median", "count": f"{metric}_n"})
        )
        parts.append(g)
    out = parts[0]
    for p in parts[1:]:
        out = out.merge(p, on=by, how="outer")
    return out


def _save_csv(df: pd.DataFrame, path: Path) -> None:
    df.to_csv(path, index=False, encoding="utf-8-sig")


def _paired_ttest(a: np.ndarray, b: np.ndarray) -> tuple[float, float, str]:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    mask = np.isfinite(a) & np.isfinite(b)
    a = a[mask]
    b = b[mask]
    if len(a) < 3:
        return np.nan, np.nan, "paired_t_insufficient_n"
    d = a - b
    mean_d = float(np.mean(d))
    sd_d = float(np.std(d, ddof=1))
    if sd_d <= 1e-12:
        return np.nan, np.nan, "paired_t_zero_variance"
    t = mean_d / (sd_d / np.sqrt(len(d)))
    # normal approximation fallback
    p = float(2.0 * (1.0 - 0.5 * (1.0 + math.erf(abs(t) / np.sqrt(2.0)))))
    return float(t), p, "paired_t_normal_approx"


def _independent_ttest(a: np.ndarray, b: np.ndarray) -> tuple[float, float, str]:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    a = a[np.isfinite(a)]
    b = b[np.isfinite(b)]
    if len(a) < 3 or len(b) < 3:
        return np.nan, np.nan, "independent_t_insufficient_n"
    ma, mb = float(np.mean(a)), float(np.mean(b))
    va, vb = float(np.var(a, ddof=1)), float(np.var(b, ddof=1))
    se = np.sqrt(va / len(a) + vb / len(b))
    if se <= 1e-12:
        return np.nan, np.nan, "independent_t_zero_variance"
    t = (ma - mb) / se
    p = float(2.0 * (1.0 - 0.5 * (1.0 + math.erf(abs(t) / np.sqrt(2.0)))))
    return float(t), p, "independent_t_normal_approx"


def _table1_manipulation_check(subject_df: pd.DataFrame, out_csv: Path) -> pd.DataFrame:
    rows = []
    human = subject_df[subject_df["experiment_mode"] == "human_only"].copy()
    if human.empty:
        out = pd.DataFrame()
        _save_csv(out, out_csv)
        return out
    indicators = ["decision_round", "preference_margin"]
    # optional extras if present
    for c in ["initial_preference_margin", "preference_switching_probability", "initial_perceived_distance", "uncertainty"]:
        if c in human.columns:
            indicators.append(c)
    for ind in indicators:
        low = human[human["scenario_group"] == "low_conflict"][["subject_id", ind]].copy()
        high = human[human["scenario_group"] == "high_conflict"][["subject_id", ind]].copy()
        merged = low.merge(high, on="subject_id", how="inner", suffixes=("_low", "_high"))
        low_v = pd.to_numeric(low[ind], errors="coerce")
        high_v = pd.to_numeric(high[ind], errors="coerce")
        if not merged.empty:
            t, p, tt = _paired_ttest(merged[f"{ind}_low"], merged[f"{ind}_high"])
            diff = float(pd.to_numeric(merged[f"{ind}_high"], errors="coerce").mean() - pd.to_numeric(merged[f"{ind}_low"], errors="coerce").mean())
            low_mean = float(pd.to_numeric(merged[f"{ind}_low"], errors="coerce").mean())
            low_sd = float(pd.to_numeric(merged[f"{ind}_low"], errors="coerce").std())
            high_mean = float(pd.to_numeric(merged[f"{ind}_high"], errors="coerce").mean())
            high_sd = float(pd.to_numeric(merged[f"{ind}_high"], errors="coerce").std())
        else:
            t, p, tt = _independent_ttest(low_v, high_v)
            diff = float(high_v.mean() - low_v.mean())
            low_mean, low_sd = float(low_v.mean()), float(low_v.std())
            high_mean, high_sd = float(high_v.mean()), float(high_v.std())
        rows.append(
            {
                "indicator": ind,
                "low_conflict_mean": low_mean,
                "low_conflict_sd": low_sd,
                "high_conflict_mean": high_mean,
                "high_conflict_sd": high_sd,
                "difference": diff,
                "test_statistic": t,
                "p_value": p,
                "test_type": tt,
            }
        )
    out = pd.DataFrame(rows)
    _save_csv(out, out_csv)
    return out


def _regression_ready_data(subject_df: pd.DataFrame, out_csv: Path) -> pd.DataFrame:
    df = subject_df.copy()
    df["attention_path_enabled"] = df["experiment_mode"].isin(["attention_only", "full_ai"]).astype(int)
    df["evaluation_path_enabled"] = df["experiment_mode"].isin(["evaluation_only", "full_ai"]).astype(int)
    df["high_conflict"] = (df["scenario_group"] == "high_conflict").astype(int)
    df["strong_prior_fixed"] = (df.get("prior_group_fixed", "") == "strong_prior").astype(int)
    df["att_x_eval"] = df["attention_path_enabled"] * df["evaluation_path_enabled"]
    df["high_x_eval"] = df["high_conflict"] * df["evaluation_path_enabled"]
    df["strong_x_eval"] = df["strong_prior_fixed"] * df["evaluation_path_enabled"]
    df["high_x_strong"] = df["high_conflict"] * df["strong_prior_fixed"]
    df["high_x_strong_x_eval"] = df["high_conflict"] * df["strong_prior_fixed"] * df["evaluation_path_enabled"]
    _save_csv(df, out_csv)
    return df


def _table2_regression_summary(reg_df: pd.DataFrame, out_csv: Path, report_note_path: Path) -> pd.DataFrame:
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

    def _ols_cluster(y_arr: np.ndarray, x_mat: np.ndarray, clusters: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        # beta
        xtx = x_mat.T @ x_mat
        xtx_inv = np.linalg.pinv(xtx)
        beta = xtx_inv @ (x_mat.T @ y_arr)
        resid = y_arr - x_mat @ beta

        # cluster-robust sandwich (subject-level)
        cluster_ids = pd.Series(clusters).astype(str).to_numpy()
        unique_ids = np.unique(cluster_ids)
        k = x_mat.shape[1]
        meat = np.zeros((k, k), dtype=float)
        for gid in unique_ids:
            idx = np.where(cluster_ids == gid)[0]
            xg = x_mat[idx, :]
            ug = resid[idx].reshape(-1, 1)
            xugu = xg.T @ ug
            meat += xugu @ xugu.T

        # small-sample correction
        n = x_mat.shape[0]
        g = len(unique_ids)
        if g > 1 and n > k:
            corr = (g / (g - 1.0)) * ((n - 1.0) / (n - k))
        else:
            corr = 1.0
        vcov = corr * (xtx_inv @ meat @ xtx_inv)
        se = np.sqrt(np.clip(np.diag(vcov), 0.0, np.inf))
        tvals = np.divide(beta, se, out=np.full_like(beta, np.nan), where=se > 1e-12)
        pvals = 2.0 * (1.0 - 0.5 * (1.0 + np.vectorize(math.erf)(np.abs(tvals) / np.sqrt(2.0))))

        # r^2
        y_bar = float(np.mean(y_arr))
        ss_tot = float(np.sum((y_arr - y_bar) ** 2))
        ss_res = float(np.sum(resid**2))
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else np.nan
        return beta, se, pvals, float(r2)

    rows = []
    for y in outcomes:
        sub = reg_df.copy()
        if y == "final_alignment_to_ai":
            sub = sub[sub["experiment_mode"] != "human_only"].copy()
        cols = [y] + predictors + ["subject_id"]
        sub = sub[cols].copy()
        for c in [y] + predictors:
            sub[c] = pd.to_numeric(sub[c], errors="coerce")
        sub["subject_id"] = pd.to_numeric(sub["subject_id"], errors="coerce")
        sub = sub.dropna(subset=[y] + predictors + ["subject_id"]).copy()
        if sub.empty:
            continue

        x = sub[predictors].to_numpy(dtype=float)
        x = np.column_stack([np.ones(len(x), dtype=float), x])  # const
        y_arr = sub[y].to_numpy(dtype=float)
        clusters = sub["subject_id"].to_numpy(dtype=int)

        beta, se, pvals, r2 = _ols_cluster(y_arr=y_arr, x_mat=x, clusters=clusters)
        names = ["const"] + predictors
        tvals = np.divide(beta, se, out=np.full_like(beta, np.nan), where=se > 1e-12)
        for i, name in enumerate(names):
            rows.append(
                {
                    "outcome": y,
                    "term": name,
                    "coef": float(beta[i]),
                    "std_err": float(se[i]),
                    "t_value": float(tvals[i]),
                    "p_value": float(pvals[i]),
                    "n_obs": int(len(sub)),
                    "r_squared": float(r2),
                    "model_note": "OLS + cluster(subject_id) SE (built-in fallback)",
                }
            )

    out = pd.DataFrame(rows)
    _save_csv(out, out_csv)
    report_note_path.write_text(
        "Regression summary generated with built-in OLS + cluster(subject_id) robust SE fallback (no statsmodels dependency).\n",
        encoding="utf-8",
    )
    return out


def _table3_alignment(subject_df: pd.DataFrame, out_csv: Path) -> pd.DataFrame:
    df = subject_df[subject_df["experiment_mode"] != "human_only"].copy()
    df["final_alignment_to_ai"] = pd.to_numeric(df["final_alignment_to_ai"], errors="coerce")
    df = df.dropna(subset=["final_alignment_to_ai"]).copy()
    g = (
        df.groupby(["scenario_group", "experiment_mode"], dropna=False)["final_alignment_to_ai"]
        .agg(["mean", "std", "count"])
        .reset_index()
        .rename(columns={"count": "n", "std": "sd"})
    )
    g["se"] = g["sd"] / np.sqrt(g["n"].clip(lower=1))
    g["ci_low"], g["ci_high"] = _ci95(g["mean"], g["sd"], g["n"])
    _save_csv(g, out_csv)
    return g


def _table4_prior_composition(subject_df: pd.DataFrame, out_csv: Path) -> pd.DataFrame:
    if "prior_group_fixed" not in subject_df.columns:
        out = pd.DataFrame(columns=["scenario_group", "experiment_mode", "prior_group_fixed", "n"])
        _save_csv(out, out_csv)
        return out
    out = (
        subject_df.groupby(["scenario_group", "experiment_mode", "prior_group_fixed"], dropna=False)
        .size()
        .reset_index(name="n")
    )
    _save_csv(out, out_csv)
    return out


def _figure4(subject_df: pd.DataFrame, fig_dir: Path, csv_dir: Path, figure_index: list[dict[str, Any]]) -> None:
    plot_df = subject_df.copy()
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    d1 = _bar_with_ci(axes[0], plot_df, "experiment_mode", "scenario_group", "attention_shift", "Panel A. Attention Shift", "attention_shift")
    d2 = _bar_with_ci(axes[1], plot_df, "experiment_mode", "scenario_group", "evaluation_revision", "Panel B. Evaluation Revision", "evaluation_revision")
    axes[1].legend(title="scenario_group")
    fig.suptitle("Figure 4. Mechanism Isolation: Attention Shift and Evaluation Revision", y=1.02)
    png, pdf = _save_figure(fig, fig_dir / "fig4_mechanism_isolation")
    data = pd.concat([d1.assign(metric="attention_shift"), d2.assign(metric="evaluation_revision")], ignore_index=True)
    _save_csv(data, csv_dir / "fig4_mechanism_isolation_data.csv")
    figure_index.append({"figure_id": "Figure4", "title": "Mechanism Isolation", "png": str(png), "pdf": str(pdf), "csv": str(csv_dir / "fig4_mechanism_isolation_data.csv"), "status": "generated", "notes": ""})


def _figure5(subject_df: pd.DataFrame, fig_dir: Path, csv_dir: Path, figure_index: list[dict[str, Any]]) -> None:
    plot_df = subject_df.copy()
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    d1 = _bar_with_ci(axes[0], plot_df, "experiment_mode", "scenario_group", "decision_round", "Panel A. Decision Round", "decision_round")
    d2 = _bar_with_ci(axes[1], plot_df, "experiment_mode", "scenario_group", "preference_margin", "Panel B. Preference Margin", "preference_margin")
    axes[1].legend(title="scenario_group")
    fig.suptitle("Figure 5. AI Pathways, Judgment Convergence, and Preference Clarity", y=1.02)
    png, pdf = _save_figure(fig, fig_dir / "fig5_judgment_convergence_preference_clarity")
    data = pd.concat([d1.assign(metric="decision_round"), d2.assign(metric="preference_margin")], ignore_index=True)
    _save_csv(data, csv_dir / "fig5_judgment_outcomes_data.csv")
    figure_index.append({"figure_id": "Figure5", "title": "Judgment Convergence and Preference Clarity", "png": str(png), "pdf": str(pdf), "csv": str(csv_dir / "fig5_judgment_outcomes_data.csv"), "status": "generated", "notes": ""})


def _prepare_trajectory_combined(runs: list[RunData]) -> pd.DataFrame:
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
    out["subject_id"] = pd.to_numeric(out["subject_id"], errors="coerce")
    out["round_t"] = pd.to_numeric(out["round_t"], errors="coerce")
    out = out.dropna(subset=["subject_id", "round_t"]).copy()
    out["subject_id"] = out["subject_id"].astype(int)
    out["round_t"] = out["round_t"].astype(int)
    return out


def _figure6(runs: list[RunData], subject_df: pd.DataFrame, fig_dir: Path, csv_dir: Path, report_dir: Path, figure_index: list[dict[str, Any]], missing_notes: list[str]) -> None:
    traj = _prepare_trajectory_combined(runs)
    needed = {"P_t_h_Option_A", "P_t_h_Option_B", "P_t_h_Option_C", "round_t", "subject_id", "experiment_mode", "scenario_group"}
    if traj.empty or not needed.issubset(set(traj.columns)):
        note = "Missing trajectory fields for Figure 6: need P_t_h_Option_A/B/C, round_t, subject_id, scenario_group, experiment_mode."
        (report_dir / "missing_trajectory_fields.md").write_text(note + "\n", encoding="utf-8")
        missing_notes.append(note)
        figure_index.append({"figure_id": "Figure6", "title": "Dynamic Trajectories", "png": "", "pdf": "", "csv": "", "status": "skipped", "notes": note})
        return

    for c in ["P_t_h_Option_A", "P_t_h_Option_B", "P_t_h_Option_C", "max_preference_current"]:
        if c in traj.columns:
            traj[c] = pd.to_numeric(traj[c], errors="coerce")

    # Figure 6A: one shared representative subject across all modes (low_conflict)
    sub_low = subject_df[subject_df["scenario_group"] == "low_conflict"].copy()
    sub_low["decision_round"] = pd.to_numeric(sub_low["decision_round"], errors="coerce")
    piv = sub_low.pivot_table(index="subject_id", columns="experiment_mode", values="decision_round", aggfunc="mean")
    piv = piv.reindex(columns=MODE_ORDER)
    rep_sid: int | None = None
    piv_complete = piv.dropna(subset=MODE_ORDER, how="any")
    if not piv_complete.empty:
        medians = piv_complete.median(axis=0)
        dist = (piv_complete - medians).abs().sum(axis=1)
        rep_sid = int(dist.sort_values(kind="stable").index[0])
    else:
        # Fallback: if no subject has all modes, use human_only median subject.
        g = sub_low[sub_low["experiment_mode"] == "human_only"][["subject_id", "decision_round"]].dropna()
        if not g.empty:
            med = float(g["decision_round"].median())
            g["dist"] = (g["decision_round"] - med).abs()
            rep_sid = int(g.sort_values(["dist", "subject_id"]).iloc[0]["subject_id"])

    fig, axes = plt.subplots(2, 2, figsize=(14, 9), sharex=True, sharey=True)
    traj_rows = []
    for ax, mode in zip(axes.flatten(), MODE_ORDER):
        if rep_sid is None:
            ax.text(0.5, 0.5, "No representative subject", ha="center", va="center")
            ax.axis("off")
            continue
        sid = rep_sid
        d = traj[(traj["scenario_group"] == "low_conflict") & (traj["experiment_mode"] == mode) & (traj["subject_id"] == sid)].copy()
        if d.empty:
            ax.text(0.5, 0.5, "No trajectory", ha="center", va="center")
            ax.axis("off")
            continue
        for opt in OPTIONS:
            col = f"P_t_h_{opt}"
            ax.plot(d["round_t"], d[col], label=opt)
            tmp = d[["round_t", col]].copy()
            tmp = tmp.rename(columns={col: "preference_value"})
            tmp["option"] = opt
            tmp["experiment_mode"] = mode
            tmp["subject_id"] = sid
            traj_rows.append(tmp)
        ax.set_title(f"{mode} (subject {sid})")
        ax.grid(alpha=0.2, linestyle="--")
    axes[0, 0].legend(loc="best")
    fig.suptitle("Figure 6A. Preference State Trajectory (Representative Subjects, Low Conflict)", y=1.02)
    png1, pdf1 = _save_figure(fig, fig_dir / "fig6_preference_state_trajectory")
    traj_out = pd.concat(traj_rows, ignore_index=True) if traj_rows else pd.DataFrame()
    _save_csv(traj_out, csv_dir / "fig6_preference_trajectory_data.csv")

    # Figure 6B: mean margin over time
    d2 = traj.copy()
    d2["top1"] = d2[[f"P_t_h_{o}" for o in OPTIONS]].max(axis=1)
    d2["top2"] = d2[[f"P_t_h_{o}" for o in OPTIONS]].apply(lambda r: np.sort(r.values)[-2], axis=1)
    d2["margin_t"] = d2["top1"] - d2["top2"]
    g2 = (
        d2.groupby(["scenario_group", "experiment_mode", "round_t"], dropna=False)["margin_t"]
        .agg(["mean", "std", "count"])
        .reset_index()
        .rename(columns={"count": "n"})
    )
    g2["ci_low"], g2["ci_high"] = _ci95(g2["mean"], g2["std"], g2["n"])
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)
    for ax, scenario in zip(axes, SCENARIO_ORDER):
        ds = g2[g2["scenario_group"] == scenario]
        for mode in MODE_ORDER:
            dm = ds[ds["experiment_mode"] == mode]
            if dm.empty:
                continue
            ax.plot(dm["round_t"], dm["mean"], label=mode)
        ax.set_title(scenario)
        ax.set_xlabel("round")
        ax.set_ylabel("top1-top2 preference margin")
        ax.grid(alpha=0.2, linestyle="--")
    axes[1].legend(loc="best")
    fig.suptitle("Figure 6B. Preference Margin Over Time", y=1.02)
    png2, pdf2 = _save_figure(fig, fig_dir / "fig6_margin_trajectory")
    _save_csv(g2, csv_dir / "fig6_margin_trajectory_data.csv")

    # Figure 6C: threshold crossing
    threshold = 0.85
    try:
        cfg = runs[0].config
        threshold = float(cfg.get("decision_threshold", 0.85))
    except Exception:
        pass
    g3 = (
        traj.groupby(["scenario_group", "experiment_mode", "round_t"], dropna=False)["max_preference_current"]
        .mean()
        .reset_index(name="mean_max_preference")
    )
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)
    for ax, scenario in zip(axes, SCENARIO_ORDER):
        ds = g3[g3["scenario_group"] == scenario]
        for mode in MODE_ORDER:
            dm = ds[ds["experiment_mode"] == mode]
            if dm.empty:
                continue
            ax.plot(dm["round_t"], dm["mean_max_preference"], label=mode)
        ax.axhline(threshold, color="red", linestyle="--", alpha=0.7, label="threshold")
        ax.set_title(scenario)
        ax.set_xlabel("round")
        ax.set_ylabel("mean max preference")
        ax.grid(alpha=0.2, linestyle="--")
    axes[1].legend(loc="best")
    fig.suptitle("Figure 6C. Threshold Crossing Plot", y=1.02)
    png3, pdf3 = _save_figure(fig, fig_dir / "fig6_threshold_crossing")
    _save_csv(g3, csv_dir / "fig6_threshold_crossing_data.csv")

    figure_index.extend(
        [
            {"figure_id": "Figure6A", "title": "Preference State Trajectory", "png": str(png1), "pdf": str(pdf1), "csv": str(csv_dir / "fig6_preference_trajectory_data.csv"), "status": "generated", "notes": ""},
            {"figure_id": "Figure6B", "title": "Margin Trajectory", "png": str(png2), "pdf": str(pdf2), "csv": str(csv_dir / "fig6_margin_trajectory_data.csv"), "status": "generated", "notes": ""},
            {"figure_id": "Figure6C", "title": "Threshold Crossing", "png": str(png3), "pdf": str(pdf3), "csv": str(csv_dir / "fig6_threshold_crossing_data.csv"), "status": "generated", "notes": ""},
        ]
    )


def _figure7(subject_df: pd.DataFrame, fig_dir: Path, csv_dir: Path, figure_index: list[dict[str, Any]]) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    metrics = ["attention_shift", "evaluation_revision", "decision_round", "preference_margin"]
    all_parts = []
    for ax, metric in zip(axes.flatten(), metrics):
        d = _bar_with_ci(ax, subject_df, "scenario_group", "experiment_mode", metric, metric, metric)
        all_parts.append(d.assign(metric=metric))
    axes[0, 1].legend(title="experiment_mode")
    fig.suptitle("Figure 7. Conflict Amplification of AI-Induced Judgment Reshaping", y=1.02)
    png, pdf = _save_figure(fig, fig_dir / "fig7_conflict_moderation")
    data = pd.concat(all_parts, ignore_index=True)
    _save_csv(data, csv_dir / "fig7_conflict_moderation_data.csv")
    figure_index.append({"figure_id": "Figure7", "title": "Conflict Moderation", "png": str(png), "pdf": str(pdf), "csv": str(csv_dir / "fig7_conflict_moderation_data.csv"), "status": "generated", "notes": ""})


def _figure8(subject_df: pd.DataFrame, fig_dir: Path, csv_dir: Path, report_dir: Path, figure_index: list[dict[str, Any]], missing_notes: list[str]) -> None:
    if "prior_group_fixed" not in subject_df.columns or subject_df["prior_group_fixed"].isna().all():
        note = "prior_group_fixed missing; Figure 8 skipped."
        missing_notes.append(note)
        (report_dir / "missing_fixed_prior_fields.md").write_text(
            "Missing prior_group_fixed for prior moderation analysis.\nRequired fields: subject_id, prior_group_fixed.\n",
            encoding="utf-8",
        )
        figure_index.append({"figure_id": "Figure8", "title": "Prior Moderation", "png": "", "pdf": "", "csv": "", "status": "skipped", "notes": note})
        return

    df = subject_df.copy()
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    metrics = ["decision_round", "preference_margin", "final_alignment_to_ai"]
    parts = []
    for ax, metric in zip(axes, metrics):
        d = _bar_with_ci(ax, df, "prior_group_fixed", "experiment_mode", metric, metric, metric)
        parts.append(d.assign(metric=metric))
    axes[-1].legend(title="experiment_mode")
    fig.suptitle("Figure 8. Prior Strength and Heterogeneous AI Influence", y=1.02)
    png, pdf = _save_figure(fig, fig_dir / "fig8_prior_moderation")
    out = pd.concat(parts, ignore_index=True)
    _save_csv(out, csv_dir / "fig8_prior_moderation_data.csv")
    figure_index.append({"figure_id": "Figure8", "title": "Prior Moderation", "png": str(png), "pdf": str(pdf), "csv": str(csv_dir / "fig8_prior_moderation_data.csv"), "status": "generated", "notes": ""})


def _figure9(subject_df: pd.DataFrame, fig_dir: Path, csv_dir: Path, report_dir: Path, figure_index: list[dict[str, Any]], missing_notes: list[str]) -> None:
    needed = ["mean_ai_confidence", "confidence_weighted_attention_pull", "confidence_uncertainty_component"]
    miss = [c for c in needed if c not in subject_df.columns]
    if miss:
        note = f"Missing confidence fields: {miss}"
        missing_notes.append(note)
        (report_dir / "missing_confidence_fields.md").write_text(
            "Missing confidence fields for Figure 9.\nNeed: mean_ai_confidence, confidence_weighted_attention_pull, confidence_uncertainty_component.\n",
            encoding="utf-8",
        )
        figure_index.append({"figure_id": "Figure9", "title": "Confidence-Gated Influence", "png": "", "pdf": "", "csv": "", "status": "skipped", "notes": note})
        return

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    parts = []
    dA = subject_df[subject_df["experiment_mode"] != "human_only"].copy()
    pA = _bar_with_ci(axes[0], dA, "experiment_mode", "scenario_group", "mean_ai_confidence", "Panel A. Mean AI Confidence", "mean_ai_confidence")
    parts.append(pA.assign(metric="mean_ai_confidence"))

    dB = subject_df[subject_df["experiment_mode"].isin(["attention_only", "full_ai"])].copy()
    pB = _bar_with_ci(axes[1], dB, "experiment_mode", "scenario_group", "confidence_weighted_attention_pull", "Panel B. Confidence-Weighted Attention Pull", "conf_weighted_pull")
    parts.append(pB.assign(metric="confidence_weighted_attention_pull"))

    dC = subject_df[subject_df["experiment_mode"] != "human_only"].copy()
    pC = _bar_with_ci(axes[2], dC, "experiment_mode", "scenario_group", "confidence_uncertainty_component", "Panel C. Confidence Uncertainty Component", "1 - Q")
    parts.append(pC.assign(metric="confidence_uncertainty_component"))
    axes[2].legend(title="scenario_group")

    fig.suptitle("Figure 9. Confidence-Gated AI Influence", y=1.02)
    png, pdf = _save_figure(fig, fig_dir / "fig9_confidence_gated_influence")
    out = pd.concat(parts, ignore_index=True)
    _save_csv(out, csv_dir / "fig9_confidence_metrics_data.csv")
    figure_index.append({"figure_id": "Figure9", "title": "Confidence-Gated Influence", "png": str(png), "pdf": str(pdf), "csv": str(csv_dir / "fig9_confidence_metrics_data.csv"), "status": "generated", "notes": ""})


def _appendix_figures(subject_df: pd.DataFrame, dirs: dict[str, Path], figure_index: list[dict[str, Any]]) -> None:
    # A1 full dashboard
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    metrics = CORE_METRICS
    parts = []
    for ax, metric in zip(axes.flatten(), metrics):
        d = _bar_with_ci(ax, subject_df, "experiment_mode", "scenario_group", metric, metric, metric)
        parts.append(d.assign(metric=metric))
    axes.flatten()[-1].axis("off")
    axes.flatten()[0].legend(title="scenario_group")
    fig.suptitle("Appendix Figure A1. Full Main Results Dashboard", y=1.02)
    png, pdf = _save_figure(fig, dirs["fig_appendix"] / "figA1_full_main_dashboard")
    _save_csv(pd.concat(parts, ignore_index=True), dirs["csv"] / "figA1_full_main_dashboard_data.csv")
    figure_index.append({"figure_id": "FigureA1", "title": "Full Main Dashboard", "png": str(png), "pdf": str(pdf), "csv": str(dirs["csv"] / "figA1_full_main_dashboard_data.csv"), "status": "generated", "notes": ""})

    # A2 full prior comparison
    if "prior_group_fixed" in subject_df.columns:
        fig, axes = plt.subplots(2, 3, figsize=(16, 10))
        parts = []
        for ax, metric in zip(axes.flatten(), metrics):
            d = _bar_with_ci(ax, subject_df, "experiment_mode", "prior_group_fixed", metric, metric, metric)
            parts.append(d.assign(metric=metric))
        axes.flatten()[-1].axis("off")
        axes.flatten()[0].legend(title="prior_group_fixed")
        fig.suptitle("Appendix Figure A2. Full Prior Group Comparison", y=1.02)
        png, pdf = _save_figure(fig, dirs["fig_appendix"] / "figA2_full_prior_group_comparison")
        _save_csv(pd.concat(parts, ignore_index=True), dirs["csv"] / "figA2_full_prior_group_comparison_data.csv")
        figure_index.append({"figure_id": "FigureA2", "title": "Full Prior Group Comparison", "png": str(png), "pdf": str(pdf), "csv": str(dirs["csv"] / "figA2_full_prior_group_comparison_data.csv"), "status": "generated", "notes": ""})

    # A3 full conflict comparison
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    parts = []
    for ax, metric in zip(axes.flatten(), metrics):
        d = _bar_with_ci(ax, subject_df, "experiment_mode", "scenario_group", metric, metric, metric)
        parts.append(d.assign(metric=metric))
    axes.flatten()[-1].axis("off")
    axes.flatten()[0].legend(title="scenario_group")
    fig.suptitle("Appendix Figure A3. Full Conflict Comparison", y=1.02)
    png, pdf = _save_figure(fig, dirs["fig_appendix"] / "figA3_full_conflict_comparison")
    _save_csv(pd.concat(parts, ignore_index=True), dirs["csv"] / "figA3_full_conflict_comparison_data.csv")
    figure_index.append({"figure_id": "FigureA3", "title": "Full Conflict Comparison", "png": str(png), "pdf": str(pdf), "csv": str(dirs["csv"] / "figA3_full_conflict_comparison_data.csv"), "status": "generated", "notes": ""})

    # A4 distributions
    for metric in metrics:
        d = subject_df.copy()
        d[metric] = pd.to_numeric(d[metric], errors="coerce")
        d = d.dropna(subset=[metric]).copy()
        if d.empty:
            continue
        fig, axes = plt.subplots(1, 3, figsize=(15, 4))
        # box
        groups_raw = [d[d["experiment_mode"] == m][metric].dropna().to_numpy(dtype=float) for m in MODE_ORDER]
        nonempty_modes = [m for m, g in zip(MODE_ORDER, groups_raw) if len(g) > 0]
        nonempty_groups = [g for g in groups_raw if len(g) > 0]
        if not nonempty_groups:
            plt.close(fig)
            continue
        axes[0].boxplot(nonempty_groups, tick_labels=nonempty_modes, showfliers=False)
        axes[0].set_title(f"Box: {metric}")
        axes[0].tick_params(axis="x", rotation=25)
        # violin
        violin_groups = []
        for g in nonempty_groups:
            if len(g) >= 2:
                violin_groups.append(g)
            elif len(g) == 1:
                violin_groups.append(np.asarray([g[0], g[0]], dtype=float))
        axes[1].violinplot(violin_groups, showmeans=True, showextrema=False)
        axes[1].set_xticks(np.arange(1, len(nonempty_modes) + 1))
        axes[1].set_xticklabels(nonempty_modes, rotation=25, ha="right")
        axes[1].set_title(f"Violin: {metric}")
        # strip
        x_map = {m: i for i, m in enumerate(nonempty_modes)}
        d_strip = d[d["experiment_mode"].isin(nonempty_modes)].copy()
        jitter = np.random.default_rng(42).normal(0, 0.06, size=len(d))
        jitter = jitter[: len(d_strip)]
        xs = d_strip["experiment_mode"].map(x_map).to_numpy(dtype=float) + jitter
        axes[2].scatter(xs, d_strip[metric].to_numpy(dtype=float), s=10, alpha=0.35)
        axes[2].set_xticks(range(len(nonempty_modes)))
        axes[2].set_xticklabels(nonempty_modes, rotation=25, ha="right")
        axes[2].set_title(f"Strip: {metric}")
        fig.suptitle(f"Appendix Figure A4. Distribution Plots - {metric}", y=1.02)
        stem = dirs["fig_appendix_dist"] / f"figA4_distribution_{metric}"
        png, pdf = _save_figure(fig, stem)
        _save_csv(d[["scenario_group", "experiment_mode", "prior_group_fixed" if "prior_group_fixed" in d.columns else "prior_group", metric]].copy(), dirs["csv"] / f"figA4_distribution_{metric}_data.csv")
        figure_index.append({"figure_id": f"FigureA4_{metric}", "title": f"Distribution {metric}", "png": str(png), "pdf": str(pdf), "csv": str(dirs["csv"] / f"figA4_distribution_{metric}_data.csv"), "status": "generated", "notes": ""})


def _diagnostics(subject_df: pd.DataFrame, dirs: dict[str, Path], figure_index: list[dict[str, Any]]) -> None:
    cols = CORE_METRICS + [c for c in CONFIDENCE_METRICS if c in subject_df.columns]
    cdf = subject_df[cols].copy()
    for c in cols:
        cdf[c] = pd.to_numeric(cdf[c], errors="coerce")
    corr = cdf.corr(numeric_only=True)
    _save_csv(corr.reset_index().rename(columns={"index": "variable"}), dirs["csv"] / "figA5_correlation_matrix.csv")
    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(corr.to_numpy(dtype=float), cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr.columns)))
    ax.set_yticks(range(len(corr.index)))
    ax.set_xticklabels(corr.columns, rotation=30, ha="right")
    ax.set_yticklabels(corr.index)
    fig.colorbar(im, ax=ax, shrink=0.8)
    ax.set_title("Appendix Figure A5. Correlation Heatmap")
    png, pdf = _save_figure(fig, dirs["fig_diag"] / "figA5_correlation_heatmap")
    figure_index.append({"figure_id": "FigureA5", "title": "Correlation Heatmap", "png": str(png), "pdf": str(pdf), "csv": str(dirs["csv"] / "figA5_correlation_matrix.csv"), "status": "generated", "notes": ""})

    # A6 scatter diagnostics
    pairs = [
        ("attention_shift", "decision_round"),
        ("evaluation_revision", "decision_round"),
        ("evaluation_revision", "preference_margin"),
        ("attention_shift", "final_alignment_to_ai"),
        ("evaluation_revision", "final_alignment_to_ai"),
        ("final_alignment_to_ai", "preference_margin"),
    ]
    for x, y in pairs:
        d = subject_df[[x, y, "experiment_mode", "scenario_group"]].copy()
        d[x] = pd.to_numeric(d[x], errors="coerce")
        d[y] = pd.to_numeric(d[y], errors="coerce")
        d = d.dropna(subset=[x, y]).copy()
        if d.empty:
            continue
        fig, ax = plt.subplots(figsize=(6.5, 5))
        for m in MODE_ORDER:
            dm = d[d["experiment_mode"] == m]
            if dm.empty:
                continue
            ax.scatter(dm[x], dm[y], s=14, alpha=0.45, label=m)
        # regression line
        xs = d[x].to_numpy(dtype=float)
        ys = d[y].to_numpy(dtype=float)
        coef = np.polyfit(xs, ys, deg=1)
        xg = np.linspace(xs.min(), xs.max(), 200)
        yg = coef[0] * xg + coef[1]
        ax.plot(xg, yg, color="black", linewidth=1.5)
        corr_val = float(np.corrcoef(xs, ys)[0, 1]) if len(d) > 1 else np.nan
        ax.set_title(f"{x} vs {y} (r={corr_val:.3f})")
        ax.set_xlabel(x)
        ax.set_ylabel(y)
        ax.grid(alpha=0.2, linestyle="--")
        ax.legend(fontsize=8)
        stem = dirs["fig_diag_scatter"] / f"figA6_{x}_vs_{y}"
        png, pdf = _save_figure(fig, stem)
        _save_csv(d, dirs["csv"] / f"figA6_{x}_vs_{y}_data.csv")
        figure_index.append({"figure_id": f"FigureA6_{x}_{y}", "title": f"{x} vs {y}", "png": str(png), "pdf": str(pdf), "csv": str(dirs["csv"] / f"figA6_{x}_vs_{y}_data.csv"), "status": "generated", "notes": ""})

    # A7 effect sizes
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
            xa = pd.to_numeric(subject_df[subject_df["experiment_mode"] == a][metric], errors="coerce").dropna().to_numpy()
            xb = pd.to_numeric(subject_df[subject_df["experiment_mode"] == b][metric], errors="coerce").dropna().to_numpy()
            if len(xa) < 3 or len(xb) < 3:
                dval = np.nan
            else:
                s_pooled = np.sqrt(((len(xa) - 1) * np.var(xa, ddof=1) + (len(xb) - 1) * np.var(xb, ddof=1)) / (len(xa) + len(xb) - 2))
                dval = (np.mean(xa) - np.mean(xb)) / s_pooled if s_pooled > 1e-12 else np.nan
            rows.append({"metric": metric, "comparison": f"{a} vs {b}", "cohens_d": dval, "n_a": len(xa), "n_b": len(xb)})
    eff = pd.DataFrame(rows)
    _save_csv(eff, dirs["csv"] / "figA7_effect_size_data.csv")
    fig, ax = plt.subplots(figsize=(10, 8))
    eff_plot = eff.dropna(subset=["cohens_d"]).copy()
    y_labels = [f"{r.metric}: {r.comparison}" for r in eff_plot.itertuples()]
    y_pos = np.arange(len(eff_plot))
    ax.errorbar(eff_plot["cohens_d"], y_pos, xerr=np.zeros(len(eff_plot)), fmt="o", color="#4C78A8")
    ax.axvline(0.0, color="black", linestyle="--", linewidth=1.0)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(y_labels, fontsize=8)
    ax.set_xlabel("Cohen's d")
    ax.set_title("Appendix Figure A7. Effect Size Forest Plot")
    ax.grid(axis="x", alpha=0.2, linestyle="--")
    png, pdf = _save_figure(fig, dirs["fig_diag"] / "figA7_effect_size_forest_plot")
    figure_index.append({"figure_id": "FigureA7", "title": "Effect Size Forest Plot", "png": str(png), "pdf": str(pdf), "csv": str(dirs["csv"] / "figA7_effect_size_data.csv"), "status": "generated", "notes": ""})


def _attribute_level_figures(traj: pd.DataFrame, subject_df: pd.DataFrame, dirs: dict[str, Path], figure_index: list[dict[str, Any]], report_dir: Path, missing_notes: list[str]) -> None:
    needed = [f"W_t_h_{a}" for a in ATTRS] + [f"W0_h_{a}" for a in ATTRS] + [f"A_t_ai_{a}" for a in ATTRS]
    if traj.empty or not all(c in traj.columns for c in needed):
        note = "Attribute-level fields missing for attribute figures."
        missing_notes.append(note)
        (report_dir / "missing_attribute_level_fields.md").write_text(
            "Missing attribute-level fields.\nNeed at least W_t_h_<attr>, W0_h_<attr>, A_t_ai_<attr> in trajectory logs.\n",
            encoding="utf-8",
        )
        return

    t = traj.copy()
    for c in needed:
        t[c] = pd.to_numeric(t[c], errors="coerce")
    # Attention shift heatmap
    rows = []
    for _, r in t.iterrows():
        for a in ATTRS:
            rows.append(
                {
                    "scenario_group": r["scenario_group"],
                    "experiment_mode": r["experiment_mode"],
                    "attribute": a,
                    "attention_shift_abs": abs(float(r[f"W_t_h_{a}"]) - float(r[f"W0_h_{a}"])) if np.isfinite(r[f"W_t_h_{a}"]) and np.isfinite(r[f"W0_h_{a}"]) else np.nan,
                    "ai_attention": float(r[f"A_t_ai_{a}"]) if np.isfinite(r[f"A_t_ai_{a}"]) else np.nan,
                }
            )
    adf = pd.DataFrame(rows)
    _save_csv(adf, dirs["csv"] / "attribute_attention_shift_long.csv")
    piv = adf.groupby(["experiment_mode", "attribute"], dropna=False)["attention_shift_abs"].mean().unstack()
    fig, ax = plt.subplots(figsize=(8, 4.5))
    im = ax.imshow(piv.to_numpy(dtype=float), cmap="YlGnBu")
    ax.set_xticks(range(len(piv.columns)))
    ax.set_xticklabels(piv.columns)
    ax.set_yticks(range(len(piv.index)))
    ax.set_yticklabels(piv.index)
    ax.set_title("Attribute Attention Shift Heatmap")
    fig.colorbar(im, ax=ax)
    png, pdf = _save_figure(fig, dirs["fig_appendix_attr"] / "attribute_attention_shift_heatmap")
    figure_index.append({"figure_id": "Attr1", "title": "Attribute Attention Shift Heatmap", "png": str(png), "pdf": str(pdf), "csv": str(dirs["csv"] / "attribute_attention_shift_long.csv"), "status": "generated", "notes": ""})

    # Evaluation revision heatmap proxy using M_t_h_Option_*_attr
    m_cols = [f"M_t_h_{opt}_{a}" for opt in OPTIONS for a in ATTRS]
    if all(c in t.columns for c in m_cols):
        rows = []
        for c in m_cols:
            t[c] = pd.to_numeric(t[c], errors="coerce")
        for _, r in t.iterrows():
            for a in ATTRS:
                vals = [r[f"M_t_h_{opt}_{a}"] for opt in OPTIONS]
                rows.append({"scenario_group": r["scenario_group"], "experiment_mode": r["experiment_mode"], "attribute": a, "evaluation_level": np.nanmean(vals)})
        edf = pd.DataFrame(rows)
        _save_csv(edf, dirs["csv"] / "attribute_evaluation_revision_long.csv")
        piv = edf.groupby(["experiment_mode", "attribute"], dropna=False)["evaluation_level"].mean().unstack()
        fig, ax = plt.subplots(figsize=(8, 4.5))
        im = ax.imshow(piv.to_numpy(dtype=float), cmap="YlOrRd")
        ax.set_xticks(range(len(piv.columns)))
        ax.set_xticklabels(piv.columns)
        ax.set_yticks(range(len(piv.index)))
        ax.set_yticklabels(piv.index)
        ax.set_title("Attribute Evaluation Revision Heatmap (proxy)")
        fig.colorbar(im, ax=ax)
        png, pdf = _save_figure(fig, dirs["fig_appendix_attr"] / "attribute_evaluation_revision_heatmap")
        figure_index.append({"figure_id": "Attr2", "title": "Attribute Evaluation Revision Heatmap", "png": str(png), "pdf": str(pdf), "csv": str(dirs["csv"] / "attribute_evaluation_revision_long.csv"), "status": "generated", "notes": "proxy based on M_t_h levels"})

    # Attribute confidence gate plot
    if "Q_t_ai" in t.columns:
        t["Q_t_ai"] = pd.to_numeric(t["Q_t_ai"], errors="coerce")
        rows = []
        for _, r in t.iterrows():
            q = float(r["Q_t_ai"]) if np.isfinite(r["Q_t_ai"]) else np.nan
            for a in ATTRS:
                if np.isfinite(r[f"A_t_ai_{a}"]) and np.isfinite(r[f"W_t_h_{a}"]) and np.isfinite(q):
                    rows.append(
                        {
                            "scenario_group": r["scenario_group"],
                            "experiment_mode": r["experiment_mode"],
                            "attribute": a,
                            "confidence_weighted_pull": q * abs(float(r[f"A_t_ai_{a}"]) - float(r[f"W_t_h_{a}"])),
                        }
                    )
        cdf = pd.DataFrame(rows)
        _save_csv(cdf, dirs["csv"] / "attribute_confidence_gate_long.csv")
        piv = cdf.groupby(["experiment_mode", "attribute"], dropna=False)["confidence_weighted_pull"].mean().unstack()
        fig, ax = plt.subplots(figsize=(8, 4.5))
        im = ax.imshow(piv.to_numpy(dtype=float), cmap="PuBuGn")
        ax.set_xticks(range(len(piv.columns)))
        ax.set_xticklabels(piv.columns)
        ax.set_yticks(range(len(piv.index)))
        ax.set_yticklabels(piv.index)
        ax.set_title("Attribute Confidence Gate Heatmap")
        fig.colorbar(im, ax=ax)
        png, pdf = _save_figure(fig, dirs["fig_appendix_attr"] / "attribute_confidence_gate_plot")
        figure_index.append({"figure_id": "Attr3", "title": "Attribute Confidence Gate Plot", "png": str(png), "pdf": str(pdf), "csv": str(dirs["csv"] / "attribute_confidence_gate_long.csv"), "status": "generated", "notes": ""})

    # Attribute uncertainty heatmap
    u_cols = [f"U_t_h_{opt}_{a}" for opt in OPTIONS for a in ATTRS]
    if all(c in t.columns for c in u_cols):
        rows = []
        for c in u_cols:
            t[c] = pd.to_numeric(t[c], errors="coerce")
        for _, r in t.iterrows():
            for a in ATTRS:
                vals = [r[f"U_t_h_{opt}_{a}"] for opt in OPTIONS]
                rows.append({"scenario_group": r["scenario_group"], "experiment_mode": r["experiment_mode"], "attribute": a, "uncertainty_level": np.nanmean(vals)})
        udf = pd.DataFrame(rows)
        _save_csv(udf, dirs["csv"] / "attribute_uncertainty_long.csv")
        piv = udf.groupby(["experiment_mode", "attribute"], dropna=False)["uncertainty_level"].mean().unstack()
        fig, ax = plt.subplots(figsize=(8, 4.5))
        im = ax.imshow(piv.to_numpy(dtype=float), cmap="magma")
        ax.set_xticks(range(len(piv.columns)))
        ax.set_xticklabels(piv.columns)
        ax.set_yticks(range(len(piv.index)))
        ax.set_yticklabels(piv.index)
        ax.set_title("Attribute Uncertainty Heatmap")
        fig.colorbar(im, ax=ax)
        png, pdf = _save_figure(fig, dirs["fig_appendix_attr"] / "attribute_uncertainty_heatmap")
        figure_index.append({"figure_id": "Attr4", "title": "Attribute Uncertainty Heatmap", "png": str(png), "pdf": str(pdf), "csv": str(dirs["csv"] / "attribute_uncertainty_long.csv"), "status": "generated", "notes": ""})

    # Low vs High difference heatmap
    if "attention_shift_abs" in adf.columns:
        low = adf[adf["scenario_group"] == "low_conflict"].groupby(["experiment_mode", "attribute"])["attention_shift_abs"].mean()
        high = adf[adf["scenario_group"] == "high_conflict"].groupby(["experiment_mode", "attribute"])["attention_shift_abs"].mean()
        diff = (high - low).reset_index(name="diff_high_minus_low")
        _save_csv(diff, dirs["csv"] / "attribute_low_high_diff.csv")
        piv = diff.pivot(index="experiment_mode", columns="attribute", values="diff_high_minus_low")
        fig, ax = plt.subplots(figsize=(8, 4.5))
        im = ax.imshow(piv.to_numpy(dtype=float), cmap="coolwarm")
        ax.set_xticks(range(len(piv.columns)))
        ax.set_xticklabels(piv.columns)
        ax.set_yticks(range(len(piv.index)))
        ax.set_yticklabels(piv.index)
        ax.set_title("Low vs High Conflict Attribute Difference")
        fig.colorbar(im, ax=ax)
        png, pdf = _save_figure(fig, dirs["fig_appendix_attr"] / "attribute_low_high_difference_heatmap")
        figure_index.append({"figure_id": "Attr5", "title": "Low vs High Attribute Difference", "png": str(png), "pdf": str(pdf), "csv": str(dirs["csv"] / "attribute_low_high_diff.csv"), "status": "generated", "notes": ""})

    # Weak vs Strong difference heatmap
    if "prior_group_fixed" in subject_df.columns:
        merge_cols = ["subject_id", "scenario_group", "experiment_mode", "prior_group_fixed"]
        tt = t.merge(subject_df[merge_cols].drop_duplicates(), on=["subject_id", "scenario_group", "experiment_mode"], how="left")
        rows = []
        for _, r in tt.iterrows():
            for a in ATTRS:
                if np.isfinite(r.get(f"W_t_h_{a}", np.nan)) and np.isfinite(r.get(f"W0_h_{a}", np.nan)):
                    rows.append({"prior_group_fixed": r["prior_group_fixed"], "experiment_mode": r["experiment_mode"], "attribute": a, "attention_shift_abs": abs(float(r[f"W_t_h_{a}"]) - float(r[f"W0_h_{a}"]))})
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
            ax.set_xticklabels(piv.columns)
            ax.set_yticks(range(len(piv.index)))
            ax.set_yticklabels(piv.index)
            ax.set_title("Weak vs Strong Prior Attribute Difference")
            fig.colorbar(im, ax=ax)
            png, pdf = _save_figure(fig, dirs["fig_appendix_attr"] / "attribute_weak_strong_difference_heatmap")
            figure_index.append({"figure_id": "Attr6", "title": "Weak vs Strong Attribute Difference", "png": str(png), "pdf": str(pdf), "csv": str(dirs["csv"] / "attribute_weak_strong_diff.csv"), "status": "generated", "notes": ""})


def _option_level_figures(runs: list[RunData], traj: pd.DataFrame, subject_df: pd.DataFrame, dirs: dict[str, Path], figure_index: list[dict[str, Any]], report_dir: Path, missing_notes: list[str]) -> None:
    needed = [f"P_t_h_{o}" for o in OPTIONS] + ["round_t", "subject_id", "scenario_group", "experiment_mode"]
    if traj.empty or not all(c in traj.columns for c in needed):
        note = "Option-level fields missing for option figures."
        missing_notes.append(note)
        (report_dir / "missing_option_level_fields.md").write_text(
            "Missing option-level fields.\nNeed P_t_h_Option_A/B/C + round_t + subject_id in trajectory logs.\n",
            encoding="utf-8",
        )
        return
    t = traj.copy()
    for c in [f"P_t_h_{o}" for o in OPTIONS]:
        t[c] = pd.to_numeric(t[c], errors="coerce")

    # 1 Option preference trajectories (mean)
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
    for ax, scenario in zip(axes, SCENARIO_ORDER):
        ds = pref[pref["scenario_group"] == scenario]
        for mode in MODE_ORDER:
            dm = ds[ds["experiment_mode"] == mode]
            if dm.empty:
                continue
            for o in OPTIONS:
                do = dm[dm["option"] == o]
                ax.plot(do["round_t"], do["mean_preference"], label=f"{mode}-{o}", alpha=0.7)
        ax.set_title(scenario)
        ax.set_xlabel("round")
        ax.set_ylabel("mean preference")
        ax.grid(alpha=0.2, linestyle="--")
    axes[1].legend(fontsize=7, ncol=2)
    fig.suptitle("Option Preference Trajectories", y=1.02)
    png, pdf = _save_figure(fig, dirs["fig_appendix_opt"] / "option_preference_trajectories")
    figure_index.append({"figure_id": "Opt1", "title": "Option Preference Trajectories", "png": str(png), "pdf": str(pdf), "csv": str(dirs["csv"] / "option_preference_trajectories.csv"), "status": "generated", "notes": ""})

    # 2 Option rank shift plot (final rounds)
    final_t = t.sort_values(["scenario_group", "experiment_mode", "subject_id", "round_t"]).groupby(["scenario_group", "experiment_mode", "subject_id"], as_index=False).tail(1)
    rank_rows = []
    for _, r in final_t.iterrows():
        vals = {o: r[f"P_t_h_{o}"] for o in OPTIONS}
        sorted_opts = sorted(vals.items(), key=lambda kv: kv[1], reverse=True)
        for rank, (opt, val) in enumerate(sorted_opts, start=1):
            rank_rows.append({"scenario_group": r["scenario_group"], "experiment_mode": r["experiment_mode"], "subject_id": r["subject_id"], "option": opt, "rank": rank, "value": val})
    rank_df = pd.DataFrame(rank_rows)
    _save_csv(rank_df, dirs["csv"] / "option_rank_shift_data.csv")
    share = rank_df[rank_df["rank"] == 1].groupby(["scenario_group", "experiment_mode", "option"]).size().reset_index(name="count")
    share["share"] = share.groupby(["scenario_group", "experiment_mode"])["count"].transform(lambda s: s / s.sum())
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    for ax, scenario in zip(axes, SCENARIO_ORDER):
        ds = share[share["scenario_group"] == scenario]
        x = np.arange(len(MODE_ORDER))
        width = 0.25
        for i, opt in enumerate(OPTIONS):
            ys = []
            for mode in MODE_ORDER:
                sel = ds[(ds["experiment_mode"] == mode) & (ds["option"] == opt)]
                ys.append(float(sel["share"].iloc[0]) if not sel.empty else 0.0)
            ax.bar(x + (i - 1) * width, ys, width=width, label=opt)
        ax.set_xticks(x)
        ax.set_xticklabels(MODE_ORDER, rotation=25, ha="right")
        ax.set_title(scenario)
        ax.set_ylabel("Top-1 share")
    axes[1].legend()
    fig.suptitle("Option Rank Shift Plot", y=1.02)
    png, pdf = _save_figure(fig, dirs["fig_appendix_opt"] / "option_rank_shift_plot")
    figure_index.append({"figure_id": "Opt2", "title": "Option Rank Shift Plot", "png": str(png), "pdf": str(pdf), "csv": str(dirs["csv"] / "option_rank_shift_data.csv"), "status": "generated", "notes": ""})

    # 3 Option competition distance heatmap from final M_t_h
    m_needed = [f"M_t_h_{opt}_{a}" for opt in OPTIONS for a in ATTRS]
    if all(c in final_t.columns for c in m_needed):
        rows = []
        for _, r in final_t.iterrows():
            m = np.asarray([[r[f"M_t_h_{opt}_{a}"] for a in ATTRS] for opt in OPTIONS], dtype=float)
            dist = np.linalg.norm(m[:, None, :] - m[None, :, :], axis=2)
            for i, oi in enumerate(OPTIONS):
                for j, oj in enumerate(OPTIONS):
                    rows.append({"scenario_group": r["scenario_group"], "experiment_mode": r["experiment_mode"], "oi": oi, "oj": oj, "distance": dist[i, j]})
        ddf = pd.DataFrame(rows)
        _save_csv(ddf, dirs["csv"] / "option_competition_distance_data.csv")
        mean_dist = ddf.groupby(["oi", "oj"])["distance"].mean().unstack()
        fig, ax = plt.subplots(figsize=(5, 4.5))
        im = ax.imshow(mean_dist.to_numpy(dtype=float), cmap="viridis")
        ax.set_xticks(range(len(OPTIONS)))
        ax.set_xticklabels(OPTIONS)
        ax.set_yticks(range(len(OPTIONS)))
        ax.set_yticklabels(OPTIONS)
        ax.set_title("Option Competition Distance Heatmap")
        fig.colorbar(im, ax=ax)
        png, pdf = _save_figure(fig, dirs["fig_appendix_opt"] / "option_competition_distance_heatmap")
        figure_index.append({"figure_id": "Opt3", "title": "Option Competition Distance Heatmap", "png": str(png), "pdf": str(pdf), "csv": str(dirs["csv"] / "option_competition_distance_data.csv"), "status": "generated", "notes": ""})

    # 4 Feedback matrix heatmap
    if "S_t_h" in final_t.columns:
        mats = []
        for v in final_t["S_t_h"].tolist():
            arr = _safe_literal_array(v)
            if arr is None:
                continue
            arr = np.asarray(arr, dtype=float)
            if arr.shape == (3, 3):
                mats.append(arr)
        if mats:
            mean_s = np.mean(np.stack(mats, axis=0), axis=0)
            sdf = pd.DataFrame(mean_s, columns=OPTIONS, index=OPTIONS)
            _save_csv(sdf.reset_index().rename(columns={"index": "option_i"}), dirs["csv"] / "feedback_matrix_mean.csv")
            fig, ax = plt.subplots(figsize=(5, 4.5))
            im = ax.imshow(mean_s, cmap="coolwarm")
            ax.set_xticks(range(len(OPTIONS)))
            ax.set_xticklabels(OPTIONS)
            ax.set_yticks(range(len(OPTIONS)))
            ax.set_yticklabels(OPTIONS)
            ax.set_title("Feedback Matrix Heatmap")
            fig.colorbar(im, ax=ax)
            png, pdf = _save_figure(fig, dirs["fig_appendix_opt"] / "feedback_matrix_heatmap")
            figure_index.append({"figure_id": "Opt4", "title": "Feedback Matrix Heatmap", "png": str(png), "pdf": str(pdf), "csv": str(dirs["csv"] / "feedback_matrix_mean.csv"), "status": "generated", "notes": ""})

    # 5 Option-level noise plot from epsilon_t
    if "epsilon_t" in t.columns:
        rows = []
        for _, r in t.iterrows():
            arr = _safe_literal_array(r["epsilon_t"])
            if arr is None:
                continue
            arr = np.asarray(arr, dtype=float).reshape(-1)
            if arr.size != 3:
                continue
            for i, opt in enumerate(OPTIONS):
                rows.append({"scenario_group": r["scenario_group"], "experiment_mode": r["experiment_mode"], "round_t": r["round_t"], "option": opt, "epsilon": float(arr[i])})
        ndf = pd.DataFrame(rows)
        if not ndf.empty:
            _save_csv(ndf, dirs["csv"] / "option_noise_data.csv")
            g = ndf.groupby(["scenario_group", "experiment_mode", "option"])["epsilon"].mean().reset_index()
            fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
            for ax, scenario in zip(axes, SCENARIO_ORDER):
                ds = g[g["scenario_group"] == scenario]
                x = np.arange(len(MODE_ORDER))
                width = 0.25
                for i, opt in enumerate(OPTIONS):
                    ys = []
                    for mode in MODE_ORDER:
                        sel = ds[(ds["experiment_mode"] == mode) & (ds["option"] == opt)]
                        ys.append(float(sel["epsilon"].iloc[0]) if not sel.empty else 0.0)
                    ax.bar(x + (i - 1) * width, ys, width=width, label=opt)
                ax.set_xticks(x)
                ax.set_xticklabels(MODE_ORDER, rotation=25, ha="right")
                ax.set_title(scenario)
                ax.set_ylabel("mean epsilon")
            axes[1].legend()
            fig.suptitle("Option-level Noise Plot", y=1.02)
            png, pdf = _save_figure(fig, dirs["fig_appendix_opt"] / "option_level_noise_plot")
            figure_index.append({"figure_id": "Opt5", "title": "Option-level Noise Plot", "png": str(png), "pdf": str(pdf), "csv": str(dirs["csv"] / "option_noise_data.csv"), "status": "generated", "notes": ""})

    # 6 Final Top-1 Choice Share Plot
    fr_rows = []
    for run in runs:
        if run.final_df.empty or "final_choice" not in run.final_df.columns:
            continue
        d = run.final_df.copy()
        d["scenario_group"] = run.scenario_group
        d["experiment_mode"] = run.experiment_mode
        fr_rows.append(d[["scenario_group", "experiment_mode", "final_choice"]].copy())
    if fr_rows:
        fr = pd.concat(fr_rows, ignore_index=True)
        share = fr.groupby(["scenario_group", "experiment_mode", "final_choice"]).size().reset_index(name="count")
        share["share"] = share.groupby(["scenario_group", "experiment_mode"])["count"].transform(lambda s: s / s.sum())
        _save_csv(share, dirs["csv"] / "final_top1_choice_share.csv")
        fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
        for ax, scenario in zip(axes, SCENARIO_ORDER):
            ds = share[share["scenario_group"] == scenario]
            x = np.arange(len(MODE_ORDER))
            width = 0.25
            opts = sorted(ds["final_choice"].dropna().unique().tolist())
            if not opts:
                opts = OPTIONS
            for i, opt in enumerate(opts):
                ys = []
                for mode in MODE_ORDER:
                    sel = ds[(ds["experiment_mode"] == mode) & (ds["final_choice"] == opt)]
                    ys.append(float(sel["share"].iloc[0]) if not sel.empty else 0.0)
                ax.bar(x + (i - (len(opts) - 1) / 2.0) * width, ys, width=width, label=opt)
            ax.set_xticks(x)
            ax.set_xticklabels(MODE_ORDER, rotation=25, ha="right")
            ax.set_title(scenario)
            ax.set_ylabel("Top-1 choice share")
        axes[1].legend()
        fig.suptitle("Final Top-1 Choice Share Plot", y=1.02)
        png, pdf = _save_figure(fig, dirs["fig_appendix_opt"] / "final_top1_choice_share_plot")
        figure_index.append({"figure_id": "Opt6", "title": "Final Top-1 Choice Share Plot", "png": str(png), "pdf": str(pdf), "csv": str(dirs["csv"] / "final_top1_choice_share.csv"), "status": "generated", "notes": ""})


def _write_figure_plan(report_path: Path) -> None:
    text = """# Figure Plan

| Figure | Title | Type | Key Fields | Placement | Theoretical Question |
|---|---|---|---|---|---|
| Figure 4 | Mechanism Isolation | 2-panel CI bar | attention_shift, evaluation_revision, experiment_mode, scenario_group | Main | Are attention/evaluation pathways successfully isolated? |
| Figure 5 | Judgment Convergence and Preference Clarity | 2-panel CI bar | decision_round, preference_margin | Main | Which pathway drives convergence and clarity? |
| Figure 6 | Dynamic Judgment Trajectories | trajectory lines | round_t, P_t_h_Option_* , max_preference_current | Main | How preferences evolve over time under each mode? |
| Figure 7 | Conflict Moderation | 4-panel interaction bar | scenario_group × experiment_mode × core metrics | Main | Does high conflict amplify AI-induced reshaping? |
| Figure 8 | Prior Moderation | 3-panel bar | prior_group_fixed, decision_round, preference_margin, final_alignment_to_ai | Main | How does fixed prior strength moderate AI influence? |
| Figure 9 | Confidence-Gated Influence | 3-panel bar | Q_t_ai-derived confidence metrics | Main | Is confidence a gate for AI influence pathways? |
| A1-A7 | Appendix Diagnostics and Robustness | dashboard/scatter/heatmap/forest | core + confidence + trajectory derived | Appendix | Robustness, diagnostics, effect-size interpretation |
"""
    report_path.write_text(text, encoding="utf-8")


def _write_interpretations(report_path: Path) -> None:
    text = """# Figure Interpretations

## Core Interpretations
1. `attention_only` reliably changes attention structure, but this pathway alone does not consistently accelerate decision convergence.
2. `evaluation_only` is the primary mechanism that reduces decision rounds and increases preference clarity in both conflict conditions.
3. `full_ai` represents coupling between attention and evaluation pathways; it should be interpreted as a coupled mechanism rather than assumed dominance over `evaluation_only`.
4. `high_conflict` increases structural reshaping pressure (attention/evaluation adjustment) while simultaneously making convergence more difficult.
5. `strong_prior` tends to converge faster, while `weak_prior` tends to exhibit greater alignment movement toward AI references.
6. `final_alignment_to_ai` is near the upper bound in several cells, indicating a ceiling effect; it is stronger as overall evidence of AI-referential convergence than as a mechanism discriminator.
7. `Q_AI(t)` should be interpreted as a confidence gate: higher confidence amplifies pathway pull, while lower confidence increases uncertainty contribution.

## Notes by Figure
- Figure 4: Confirms intended pathway isolation by contrasting attention and evaluation movement directly.
- Figure 5: Shows that evaluation channel is tightly linked to behavioral convergence outcomes.
- Figure 6: Reveals temporal pathway differences that are hidden in endpoint-only summaries.
- Figure 7: Indicates conflict-conditional amplification and resistance coexistence.
- Figure 8: Demonstrates heterogeneous AI influence conditioned by fixed prior strength.
- Figure 9: Provides mechanism-level confidence gating evidence from Q-driven metrics.
"""
    report_path.write_text(text, encoding="utf-8")


def _build_judgment_outcome_summary(subject_df: pd.DataFrame) -> pd.DataFrame:
    return _summary_with_ci(subject_df, ["scenario_group", "experiment_mode", "prior_group_fixed"], ["decision_round", "preference_margin", "final_alignment_to_ai"])


def _build_mechanism_isolation_summary(subject_df: pd.DataFrame) -> pd.DataFrame:
    return _summary_with_ci(subject_df, ["scenario_group", "experiment_mode", "prior_group_fixed"], ["attention_shift", "evaluation_revision"])


def _build_conflict_moderation_summary(subject_df: pd.DataFrame) -> pd.DataFrame:
    return _summary_with_ci(subject_df, ["scenario_group", "experiment_mode"], ["attention_shift", "evaluation_revision", "decision_round", "preference_margin"])


def _build_prior_moderation_summary(subject_df: pd.DataFrame) -> pd.DataFrame:
    return _summary_with_ci(subject_df, ["scenario_group", "experiment_mode", "prior_group_fixed"], ["decision_round", "preference_margin", "final_alignment_to_ai"])


def _build_confidence_metrics_summary(subject_df: pd.DataFrame) -> pd.DataFrame:
    cols = [c for c in CONFIDENCE_METRICS if c in subject_df.columns]
    if not cols:
        return pd.DataFrame()
    return _summary_with_ci(subject_df, ["scenario_group", "experiment_mode", "prior_group_fixed"], cols)


def main() -> None:
    parser = argparse.ArgumentParser(description="Extended vis analysis for 50-50 engineer-way outputs.")
    parser.add_argument(
        "--input-root",
        type=str,
        default="outputs/50-50-engineer-way",
        help="Root folder containing 8 output run folders.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs/50-50-engineer-way/vis_analysis_extended",
        help="Extended analysis output directory.",
    )
    parser.add_argument(
        "--prior-label-csv",
        type=str,
        default="data_source/Wellbeing_balanced_100_threshold_0p3095_prior_labels_seq_1_100.csv",
        help="Fixed prior label CSV (subject_id + prior_group_fixed or prior_group).",
    )
    parser.add_argument(
        "--prior-group-col",
        type=str,
        default="prior_group_fixed",
        help="Prior grouping column used for main/appendix prior analyses (default: prior_group_fixed).",
    )
    args = parser.parse_args()

    root = Path(args.input_root)
    out_root = Path(args.output_dir)
    dirs = _ensure_dirs(out_root)

    runs, load_warnings = _load_runs(root)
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

    subject_df = _build_subject_level_extended(runs)
    if subject_df.empty:
        raise SystemExit("No subject-level data could be built from selected folders.")

    missing_notes: list[str] = []
    fixed_prior_ok = False
    if Path(args.prior_label_csv).exists():
        fixed_df = _load_fixed_prior_labels(Path(args.prior_label_csv))
        subject_df = _apply_fixed_prior(subject_df, fixed_df)
        fixed_prior_ok = "prior_group_fixed" in subject_df.columns and subject_df["prior_group_fixed"].notna().any()
    else:
        missing_notes.append(
            "Fixed prior label CSV not found. Provide subject_id + prior_group_fixed (or prior_group) for prior moderation."
        )
        subject_df["prior_group_fixed"] = np.nan
        subject_df["prior_certainty_score_baseline"] = np.nan
        subject_df["prior_group_scenario"] = subject_df.get("prior_group", np.nan)
        subject_df["prior_certainty_score_scenario"] = subject_df.get("prior_certainty_score", np.nan)

    # Allow configurable prior grouping column while keeping existing function contracts.
    chosen_prior_col = str(args.prior_group_col).strip()
    if chosen_prior_col and chosen_prior_col in subject_df.columns:
        if chosen_prior_col != "prior_group_fixed":
            subject_df["prior_group_fixed_original"] = subject_df.get("prior_group_fixed", np.nan)
        subject_df["prior_group_fixed"] = subject_df[chosen_prior_col]
    else:
        missing_notes.append(
            f"Configured prior_group_col='{chosen_prior_col}' not found. Fallback to 'prior_group_fixed'."
        )

    # Save extended subject and summary CSVs
    _save_csv(subject_df, dirs["csv"] / "main_results_subject_level_extended.csv")
    by = ["scenario_group", "experiment_mode", "prior_group_fixed"]
    summary_df = _summary_with_ci(subject_df, by, CORE_METRICS)
    _save_csv(summary_df, dirs["csv"] / "main_results_summary_extended.csv")

    # Additional summaries required
    _save_csv(_build_mechanism_isolation_summary(subject_df), dirs["csv"] / "mechanism_isolation_summary.csv")
    _save_csv(_build_judgment_outcome_summary(subject_df), dirs["csv"] / "judgment_outcome_summary.csv")
    _save_csv(_build_prior_moderation_summary(subject_df), dirs["csv"] / "prior_moderation_summary.csv")
    _save_csv(_build_conflict_moderation_summary(subject_df), dirs["csv"] / "conflict_moderation_summary.csv")
    _save_csv(_build_confidence_metrics_summary(subject_df), dirs["csv"] / "confidence_metrics_summary.csv")

    # tables
    _table1_manipulation_check(subject_df, dirs["tables"] / "table1_manipulation_check.csv")
    reg_df = _regression_ready_data(subject_df, dirs["csv"] / "regression_ready_data.csv")
    _table2_regression_summary(reg_df, dirs["tables"] / "table2_regression_summary.csv", dirs["report"] / "table2_regression_note.md")
    _table3_alignment(subject_df, dirs["tables"] / "table3_final_alignment_to_ai.csv")
    _table4_prior_composition(subject_df, dirs["tables"] / "table4_prior_group_composition.csv")

    # Compatibility filenames requested
    _save_csv(_table1_manipulation_check(subject_df, dirs["csv"] / "manipulation_check_conflict.csv"), dirs["csv"] / "manipulation_check_conflict.csv")
    _save_csv(_table3_alignment(subject_df, dirs["csv"] / "table_alignment_to_ai.csv"), dirs["csv"] / "table_alignment_to_ai.csv")
    _save_csv(_table4_prior_composition(subject_df, dirs["tables"] / "table_prior_group_composition.csv"), dirs["tables"] / "table_prior_group_composition.csv")

    figure_index: list[dict[str, Any]] = []
    _figure4(subject_df, dirs["fig_main"], dirs["csv"], figure_index)
    _figure5(subject_df, dirs["fig_main"], dirs["csv"], figure_index)
    _figure6(runs, subject_df, dirs["fig_traj"], dirs["csv"], dirs["report"], figure_index, missing_notes)
    _figure7(subject_df, dirs["fig_mod"], dirs["csv"], figure_index)
    _figure8(subject_df, dirs["fig_mod"], dirs["csv"], dirs["report"], figure_index, missing_notes)
    _figure9(subject_df, dirs["fig_conf"], dirs["csv"], dirs["report"], figure_index, missing_notes)
    _appendix_figures(subject_df, dirs, figure_index)
    _diagnostics(subject_df, dirs, figure_index)
    traj_all = _prepare_trajectory_combined(runs)
    _attribute_level_figures(traj_all, subject_df, dirs, figure_index, dirs["report"], missing_notes)
    _option_level_figures(runs, traj_all, subject_df, dirs, figure_index, dirs["report"], missing_notes)

    # figure index
    fig_idx_df = pd.DataFrame(figure_index)
    _save_csv(fig_idx_df, dirs["csv"] / "figure_index.csv")

    # data quality report
    _data_quality_markdown(
        report_path=dirs["report"] / "data_quality_check.md",
        run_info=run_info,
        warnings=load_warnings,
        subject_df=subject_df,
        fixed_prior_ok=fixed_prior_ok,
        missing_fields_notes=missing_notes,
    )
    _write_figure_plan(dirs["report"] / "figure_plan.md")
    _write_interpretations(dirs["report"] / "figure_interpretations.md")
    (dirs["report"] / "prior_group_column_used.md").write_text(
        f"prior_group_col={args.prior_group_col}\n",
        encoding="utf-8",
    )

    # extra report for unresolved missing notes
    if missing_notes:
        (dirs["report"] / "missing_fields_summary.md").write_text("\n".join(f"- {n}" for n in missing_notes) + "\n", encoding="utf-8")

    print("Extended vis analysis completed.")
    print(f"Output root: {dirs['root']}")
    print(f"Figure index: {dirs['csv'] / 'figure_index.csv'}")
    print(f"Data quality report: {dirs['report'] / 'data_quality_check.md'}")


if __name__ == "__main__":
    main()
