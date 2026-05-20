from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .analysis_utils import (
    BASE_COLUMNS,
    CONFIDENCE_COLUMNS,
    METRIC_COLUMNS,
    TARGET_FEEDBACK_MODE,
    TARGET_UNCERTAINTY_MODE,
    ensure_columns,
    infer_scenario_group_from_folder,
    infer_scenario_group_from_name,
    normalize_experiment_mode,
    normalize_scenario_group,
    safe_read_csv,
)


@dataclass
class RunSelection:
    folder: str
    scenario_group: str | None = None
    experiment_mode: str | None = None


def _ask_choice(prompt: str, valid: list[str], default: str | None = None) -> str:
    valid_lower = [v.lower() for v in valid]
    while True:
        suffix = f" [{default}]" if default else ""
        raw = input(f"{prompt}{suffix}: ").strip().lower()
        if not raw and default:
            return default
        if raw in valid_lower:
            return raw
        print(f"Invalid value. Allowed: {', '.join(valid)}")


def _select_folder_with_gui() -> str | None:
    try:
        import tkinter as tk
        from tkinter import filedialog

        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        folder = filedialog.askdirectory(title="Select experiment output folder")
        root.destroy()
        return folder or None
    except Exception as exc:
        print(f"[warning] GUI folder picker not available: {exc}")
        return None


def _read_config_used(config_path: Path) -> dict[str, Any]:
    if not config_path.exists():
        return {}
    try:
        return json.loads(config_path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _infer_metadata_from_files(folder: Path) -> dict[str, Any]:
    meta: dict[str, Any] = {}
    config_payload = _read_config_used(folder / "config_used.json")
    cfg = config_payload.get("config", {}) if isinstance(config_payload, dict) else {}

    scenario_name = cfg.get("scenario_name")
    experiment_mode = cfg.get("experiment_mode")
    feedback_mode = cfg.get("feedback_mode")
    uncertainty_mode = cfg.get("uncertainty_mode")

    final_path = folder / "final_results" / "final_results.csv"
    if final_path.exists():
        final_df = safe_read_csv(final_path)
        if scenario_name is None and "scenario_name" in final_df.columns and not final_df.empty:
            scenario_name = final_df["scenario_name"].iloc[0]
        if experiment_mode is None and "experiment_mode" in final_df.columns and not final_df.empty:
            experiment_mode = final_df["experiment_mode"].iloc[0]

    folder_group = infer_scenario_group_from_folder(folder)
    meta["scenario_name"] = scenario_name
    meta["scenario_group"] = folder_group or infer_scenario_group_from_name(scenario_name)
    meta["scenario_group_from_folder"] = folder_group
    meta["experiment_mode"] = normalize_experiment_mode(experiment_mode)
    meta["feedback_mode"] = str(feedback_mode).strip().lower() if feedback_mode is not None else None
    meta["uncertainty_mode"] = (
        str(uncertainty_mode).strip().lower() if uncertainty_mode is not None else None
    )
    return meta


def _prompt_selection(idx: int, expected: int, use_gui: bool) -> RunSelection | None:
    print(f"\nSelect run {idx}/{expected}")
    folder_raw = None
    if use_gui:
        folder_raw = _select_folder_with_gui()
        if folder_raw:
            print(f"Selected: {folder_raw}")
    if not folder_raw:
        folder_raw = input("Folder path (empty to finish): ").strip()
        if not folder_raw:
            return None

    folder = Path(folder_raw).expanduser().resolve()
    if not folder.exists():
        print(f"[warning] folder not found: {folder}")
    auto_meta = _infer_metadata_from_files(folder)
    default_scenario = auto_meta.get("scenario_group")
    default_mode = auto_meta.get("experiment_mode")

    scenario_group = _ask_choice(
        "scenario_group (low_conflict/high_conflict)",
        ["low_conflict", "high_conflict"],
        default=default_scenario or "low_conflict",
    )
    experiment_mode = _ask_choice(
        "experiment_mode (human_only/attention_only/evaluation_only/full_ai)",
        ["human_only", "attention_only", "evaluation_only", "full_ai"],
        default=default_mode or "human_only",
    )
    return RunSelection(folder=str(folder), scenario_group=scenario_group, experiment_mode=experiment_mode)


def collect_run_selections_interactive(expected_runs: int = 8) -> list[RunSelection]:
    use_gui = _ask_choice("Use GUI folder picker? (yes/no)", ["yes", "no"], default="yes") == "yes"
    selections: list[RunSelection] = []
    for idx in range(1, expected_runs + 1):
        item = _prompt_selection(idx=idx, expected=expected_runs, use_gui=use_gui)
        if item is None:
            break
        selections.append(item)
    return selections


def load_run_selections_from_json(config_path: Path) -> list[RunSelection]:
    payload = json.loads(config_path.read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        raise ValueError("Config JSON must be a list of run objects.")
    selections: list[RunSelection] = []
    for idx, row in enumerate(payload, start=1):
        if not isinstance(row, dict):
            raise ValueError(f"Config row {idx} must be an object.")
        folder = str(row.get("folder", "")).strip()
        if not folder:
            raise ValueError(f"Config row {idx} missing 'folder'.")
        scenario_group = normalize_scenario_group(row.get("scenario_group"))
        experiment_mode = normalize_experiment_mode(row.get("experiment_mode"))
        selections.append(
            RunSelection(folder=folder, scenario_group=scenario_group, experiment_mode=experiment_mode)
        )
    return selections


def _safe_numeric(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    out = df.copy()
    for col in cols:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce")
    return out


def _build_confidence_subject_rowset(ai_df: pd.DataFrame) -> pd.DataFrame:
    cols = ["subject_id"] + CONFIDENCE_COLUMNS
    if ai_df.empty or "subject_id" not in ai_df.columns or "Q_t_ai" not in ai_df.columns:
        return pd.DataFrame(columns=cols)

    work = ai_df.copy()
    work["subject_id"] = pd.to_numeric(work["subject_id"], errors="coerce")
    work["Q_t_ai"] = pd.to_numeric(work["Q_t_ai"], errors="coerce")
    if "round_t" in work.columns:
        work["round_t"] = pd.to_numeric(work["round_t"], errors="coerce")
    else:
        work["round_t"] = np.nan
    work = work.dropna(subset=["subject_id", "Q_t_ai"]).copy()
    if work.empty:
        return pd.DataFrame(columns=cols)
    work["subject_id"] = work["subject_id"].astype(int)

    grouped = work.groupby("subject_id", dropna=False)
    stat = grouped["Q_t_ai"].agg(["mean", "std", "min", "max", "count"]).reset_index()
    stat = stat.rename(
        columns={
            "mean": "confidence_mean",
            "std": "confidence_std",
            "min": "confidence_min",
            "max": "confidence_max",
            "count": "confidence_rounds",
        }
    )
    stat["confidence_range"] = stat["confidence_max"] - stat["confidence_min"]
    stat["confidence_std"] = stat["confidence_std"].fillna(0.0)

    work_sorted = work.sort_values(["subject_id", "round_t"], kind="stable")
    final_q = work_sorted.groupby("subject_id", dropna=False).tail(1)[["subject_id", "Q_t_ai"]]
    final_q = final_q.rename(columns={"Q_t_ai": "confidence_final"})

    out = stat.merge(final_q, on="subject_id", how="left")
    out = ensure_columns(out, cols)
    return out[cols].copy()


def _build_subject_level_rowset(
    folder: Path,
    selection: RunSelection,
    inferred_meta: dict[str, Any],
    final_df: pd.DataFrame,
    mechanism_df: pd.DataFrame,
    confidence_df: pd.DataFrame,
    prior_threshold_override: float | None = None,
) -> pd.DataFrame:
    subject_ids: set[int] = set()
    for df in [final_df, mechanism_df]:
        if "subject_id" in df.columns:
            subject_ids.update(pd.to_numeric(df["subject_id"], errors="coerce").dropna().astype(int).tolist())
    if not subject_ids:
        return pd.DataFrame(columns=BASE_COLUMNS + METRIC_COLUMNS)

    base = pd.DataFrame({"subject_id": sorted(subject_ids)})
    final_pick = final_df.copy()
    mechanism_pick = mechanism_df.copy()

    keep_final = [
        "subject_id",
        "decision_round",
        "prior_group",
        "prior_certainty_score",
        "scenario_name",
        "experiment_mode",
    ]
    keep_mech = [
        "subject_id",
        "attention_shift",
        "evaluation_revision",
        "preference_margin",
        "decision_round",
        "final_alignment_to_ai",
        "prior_group",
        "prior_certainty_score",
        "scenario_name",
        "experiment_mode",
    ]
    final_pick = ensure_columns(final_pick, keep_final)[keep_final]
    mechanism_pick = ensure_columns(mechanism_pick, keep_mech)[keep_mech]
    final_pick["subject_id"] = pd.to_numeric(final_pick["subject_id"], errors="coerce").astype("Int64")
    mechanism_pick["subject_id"] = pd.to_numeric(mechanism_pick["subject_id"], errors="coerce").astype("Int64")
    final_pick = final_pick.dropna(subset=["subject_id"]).copy()
    mechanism_pick = mechanism_pick.dropna(subset=["subject_id"]).copy()
    final_pick["subject_id"] = final_pick["subject_id"].astype(int)
    mechanism_pick["subject_id"] = mechanism_pick["subject_id"].astype(int)

    if not final_pick.empty:
        final_pick = final_pick.drop_duplicates(subset=["subject_id"], keep="last")
    if not mechanism_pick.empty:
        mechanism_pick = mechanism_pick.drop_duplicates(subset=["subject_id"], keep="last")

    out = base.merge(final_pick, on="subject_id", how="left", suffixes=("", "_final"))
    out = out.merge(mechanism_pick, on="subject_id", how="left", suffixes=("", "_mech"))
    if not confidence_df.empty:
        conf = confidence_df.copy()
        conf["subject_id"] = pd.to_numeric(conf["subject_id"], errors="coerce").astype("Int64")
        conf = conf.dropna(subset=["subject_id"]).copy()
        conf["subject_id"] = conf["subject_id"].astype(int)
        conf = conf.drop_duplicates(subset=["subject_id"], keep="last")
        out = out.merge(conf, on="subject_id", how="left")

    out["prior_group"] = out["prior_group"].combine_first(out.get("prior_group_mech"))
    out["prior_certainty_score"] = out["prior_certainty_score"].combine_first(
        out.get("prior_certainty_score_mech")
    )
    out["scenario_name"] = out["scenario_name"].combine_first(out.get("scenario_name_mech"))
    out["experiment_mode"] = out["experiment_mode"].combine_first(out.get("experiment_mode_mech"))
    out["decision_round"] = out["decision_round"].combine_first(out.get("decision_round_mech"))

    scenario_group = (
        normalize_scenario_group(selection.scenario_group)
        or inferred_meta.get("scenario_group_from_folder")
        or inferred_meta.get("scenario_group")
    )
    if scenario_group is None:
        scenario_group = infer_scenario_group_from_name(out["scenario_name"].iloc[0] if not out.empty else None)
    out["scenario_group"] = scenario_group or "low_conflict"

    mode = normalize_experiment_mode(selection.experiment_mode) or inferred_meta.get("experiment_mode")
    out["experiment_mode"] = (
        out["experiment_mode"].map(normalize_experiment_mode).fillna(mode or "human_only")
    )

    out["feedback_mode"] = inferred_meta.get("feedback_mode") or TARGET_FEEDBACK_MODE
    out["uncertainty_mode"] = inferred_meta.get("uncertainty_mode") or TARGET_UNCERTAINTY_MODE
    out["source_folder"] = str(folder)
    if prior_threshold_override is not None:
        threshold = float(prior_threshold_override)
        out["prior_certainty_score"] = pd.to_numeric(out["prior_certainty_score"], errors="coerce")
        out["prior_group"] = np.where(
            out["prior_certainty_score"].notna() & (out["prior_certainty_score"] >= threshold),
            "strong_prior",
            np.where(out["prior_certainty_score"].notna(), "weak_prior", "unknown"),
        )
    else:
        out["prior_group"] = out["prior_group"].fillna("unknown")
    scenario_name_fallback = np.where(
        out["scenario_group"] == "high_conflict", "wellbeing_high_conflict", "wellbeing_default"
    )
    out["scenario_name"] = out["scenario_name"].where(out["scenario_name"].notna(), scenario_name_fallback)

    out = ensure_columns(out, BASE_COLUMNS + METRIC_COLUMNS + CONFIDENCE_COLUMNS)
    out = _safe_numeric(out, METRIC_COLUMNS + CONFIDENCE_COLUMNS)
    keep_cols = BASE_COLUMNS + METRIC_COLUMNS + CONFIDENCE_COLUMNS
    return out[keep_cols].copy()


def load_and_merge_runs(
    selections: list[RunSelection],
    enforce_engineer_way: bool = True,
    prior_threshold_override: float | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    warnings: list[str] = []
    all_subject_rows: list[pd.DataFrame] = []
    run_rows: list[dict[str, Any]] = []

    for idx, sel in enumerate(selections, start=1):
        folder = Path(sel.folder).expanduser().resolve()
        meta = _infer_metadata_from_files(folder)

        final_path = folder / "final_results" / "final_results.csv"
        mechanism_path = folder / "analysis" / "mechanism_metrics.csv"
        trajectory_path = folder / "trajectory_logs" / "trajectory_logs.csv"
        ai_path = folder / "ai_logs" / "ai_logs.csv"
        config_path = folder / "config_used.json"

        final_df = safe_read_csv(final_path) if final_path.exists() else pd.DataFrame()
        mechanism_df = safe_read_csv(mechanism_path) if mechanism_path.exists() else pd.DataFrame()
        trajectory_df = safe_read_csv(trajectory_path) if trajectory_path.exists() else pd.DataFrame()
        ai_df = safe_read_csv(ai_path) if ai_path.exists() else pd.DataFrame()
        _ = _read_config_used(config_path)
        confidence_df = _build_confidence_subject_rowset(ai_df)

        missing_files = []
        for p in [final_path, mechanism_path, trajectory_path, ai_path, config_path]:
            if not p.exists():
                missing_files.append(str(p))
        if missing_files:
            warnings.append(f"[run {idx}] missing files in {folder}: " + "; ".join(missing_files))

        feedback_mode = meta.get("feedback_mode")
        uncertainty_mode = meta.get("uncertainty_mode")
        if enforce_engineer_way:
            feedback_ok = feedback_mode in {None, "", TARGET_FEEDBACK_MODE}
            uncertainty_ok = uncertainty_mode in {None, "", TARGET_UNCERTAINTY_MODE}
            if not feedback_ok or not uncertainty_ok:
                warnings.append(
                    f"[run {idx}] skipped (not engineer-way): folder={folder}, "
                    f"feedback_mode={feedback_mode}, uncertainty_mode={uncertainty_mode}"
                )
                continue

        subject_df = _build_subject_level_rowset(
            folder=folder,
            selection=sel,
            inferred_meta=meta,
            final_df=final_df,
            mechanism_df=mechanism_df,
            confidence_df=confidence_df,
            prior_threshold_override=prior_threshold_override,
        )
        if subject_df.empty:
            warnings.append(f"[run {idx}] no subject-level rows available after merge: {folder}")
            continue

        all_subject_rows.append(subject_df)
        run_rows.append(
            {
                "folder": str(folder),
                "scenario_group": subject_df["scenario_group"].iloc[0],
                "experiment_mode": subject_df["experiment_mode"].iloc[0],
                "scenario_name": subject_df["scenario_name"].iloc[0],
                "feedback_mode": subject_df["feedback_mode"].iloc[0],
                "uncertainty_mode": subject_df["uncertainty_mode"].iloc[0],
                "subjects": int(subject_df["subject_id"].nunique()),
                "has_final_results": not final_df.empty,
                "has_mechanism_metrics": not mechanism_df.empty,
                "has_trajectory_logs": not trajectory_df.empty,
                "has_ai_logs": not ai_df.empty,
            }
        )

    if all_subject_rows:
        merged = pd.concat(all_subject_rows, ignore_index=True)
    else:
        merged = pd.DataFrame(columns=BASE_COLUMNS + METRIC_COLUMNS)
    run_info = pd.DataFrame(run_rows)
    return merged, run_info, warnings
