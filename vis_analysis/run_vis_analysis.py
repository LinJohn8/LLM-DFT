from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import pandas as pd

if __package__ is None or __package__ == "":
    sys.path.append(str(Path(__file__).resolve().parent.parent))
    from vis_analysis.analysis_loader import (  # type: ignore
        collect_run_selections_interactive,
        load_and_merge_runs,
        load_run_selections_from_json,
    )
    from vis_analysis.analysis_plots import (  # type: ignore
        plot_alignment_to_ai,
        plot_confidence_by_mode,
        plot_decision_round,
        plot_main_dashboard,
        plot_mechanism_by_mode,
        plot_prior_group_comparison,
        plot_scenario_comparison,
    )
    from vis_analysis.analysis_utils import (  # type: ignore
        BASE_COLUMNS,
        CONFIDENCE_COLUMNS,
        METRIC_COLUMNS,
        build_confidence_summary,
        build_main_results_summary,
        build_next_analysis_run_dir,
    )
else:
    from .analysis_loader import collect_run_selections_interactive, load_and_merge_runs, load_run_selections_from_json
    from .analysis_plots import (
        plot_alignment_to_ai,
        plot_confidence_by_mode,
        plot_decision_round,
        plot_main_dashboard,
        plot_mechanism_by_mode,
        plot_prior_group_comparison,
        plot_scenario_comparison,
    )
    from .analysis_utils import (
        BASE_COLUMNS,
        CONFIDENCE_COLUMNS,
        METRIC_COLUMNS,
        build_confidence_summary,
        build_main_results_summary,
        build_next_analysis_run_dir,
    )


def _save_warnings(warnings: list[str], out_path: Path) -> None:
    if not warnings:
        out_path.write_text("No warnings.\n", encoding="utf-8")
        return
    out_path.write_text("\n".join(warnings) + "\n", encoding="utf-8")


def _save_selected_runs_json(out_path: Path, records: pd.DataFrame) -> None:
    payload = records.to_dict(orient="records")
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _apply_fixed_prior_labels(subject_df: pd.DataFrame, prior_label_csv: Path) -> tuple[pd.DataFrame, str]:
    label_df = pd.read_csv(prior_label_csv)
    required = {"subject_id", "prior_group"}
    if not required.issubset(set(label_df.columns)):
        raise ValueError(f"prior-label CSV must contain columns: {sorted(required)}")

    label_df = label_df[["subject_id", "prior_group"]].copy()
    label_df["subject_id"] = pd.to_numeric(label_df["subject_id"], errors="coerce")
    label_df = label_df.dropna(subset=["subject_id"]).copy()
    label_df["subject_id"] = label_df["subject_id"].astype(int)
    label_df["prior_group"] = label_df["prior_group"].astype(str).str.strip().str.lower()
    label_df = label_df[label_df["prior_group"].isin({"weak_prior", "strong_prior"})].copy()
    label_df = label_df.drop_duplicates(subset=["subject_id"], keep="last")

    out = subject_df.copy()
    out["subject_id"] = pd.to_numeric(out["subject_id"], errors="coerce")
    out = out.dropna(subset=["subject_id"]).copy()
    out["subject_id"] = out["subject_id"].astype(int)
    out = out.merge(label_df, on="subject_id", how="left", suffixes=("", "_fixed"))
    fixed_col = "prior_group_fixed"
    if fixed_col in out.columns:
        out["prior_group"] = out[fixed_col].fillna(out["prior_group"])
        out = out.drop(columns=[fixed_col])

    missing = int(out["prior_group"].isna().sum())
    summary = (
        f"fixed_prior_labels_source={prior_label_csv}; "
        f"label_rows={len(label_df)}; unmatched_subject_rows={missing}"
    )
    return out, summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Result analysis and visualization for 8 LLM-DFT runs.")
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Optional JSON config path for selected runs.",
    )
    parser.add_argument(
        "--expected-runs",
        type=int,
        default=8,
        help="Expected number of runs in interactive mode.",
    )
    parser.add_argument(
        "--prior-threshold",
        type=float,
        default=None,
        help="Optional override threshold to re-label prior_group from prior_certainty_score.",
    )
    parser.add_argument(
        "--prior-label-csv",
        type=str,
        default=None,
        help="Optional CSV with subject_id,prior_group to force fixed prior labels during visualization.",
    )
    args = parser.parse_args()

    if args.config:
        selections = load_run_selections_from_json(Path(args.config))
    else:
        selections = collect_run_selections_interactive(expected_runs=max(1, int(args.expected_runs)))

    if not selections:
        raise SystemExit("No runs selected.")

    subject_df, run_info_df, warnings = load_and_merge_runs(
        selections,
        enforce_engineer_way=True,
        prior_threshold_override=args.prior_threshold,
    )
    if subject_df.empty:
        print("\n".join(warnings) if warnings else "")
        raise SystemExit("No valid engineer-way data rows found from selected runs.")

    subject_df = subject_df.copy()
    subject_df = subject_df[BASE_COLUMNS + METRIC_COLUMNS + CONFIDENCE_COLUMNS]
    fixed_prior_note = ""
    if args.prior_label_csv:
        subject_df, fixed_prior_note = _apply_fixed_prior_labels(subject_df, Path(args.prior_label_csv))

    out_root = Path("outputs") / "vis_analysis"
    run_dir = build_next_analysis_run_dir(out_root)

    summary_df = build_main_results_summary(subject_df)
    confidence_subject_df = subject_df[BASE_COLUMNS + CONFIDENCE_COLUMNS].copy()
    confidence_summary_df = build_confidence_summary(confidence_subject_df)

    subject_csv = run_dir / "main_results_subject_level.csv"
    summary_csv = run_dir / "main_results_summary.csv"
    confidence_subject_csv = run_dir / "confidence_subject_level.csv"
    confidence_summary_csv = run_dir / "confidence_summary.csv"
    run_info_csv = run_dir / "selected_runs_summary.csv"
    warnings_txt = run_dir / "warnings.txt"
    selected_json = run_dir / "selected_runs_summary.json"

    subject_df.to_csv(subject_csv, index=False, encoding="utf-8-sig")
    summary_df.to_csv(summary_csv, index=False, encoding="utf-8-sig")
    confidence_subject_df.to_csv(confidence_subject_csv, index=False, encoding="utf-8-sig")
    confidence_summary_df.to_csv(confidence_summary_csv, index=False, encoding="utf-8-sig")
    run_info_df.to_csv(run_info_csv, index=False, encoding="utf-8-sig")
    _save_selected_runs_json(selected_json, run_info_df)
    _save_warnings(warnings, warnings_txt)
    if args.prior_threshold is not None:
        (run_dir / "prior_threshold_override.txt").write_text(
            f"prior_threshold_override={args.prior_threshold}\n",
            encoding="utf-8",
        )
    if args.prior_label_csv:
        (run_dir / "prior_label_override.txt").write_text(
            fixed_prior_note + "\n",
            encoding="utf-8",
        )

    plot_mechanism_by_mode(subject_df, run_dir / "fig_mechanism_by_mode.png")
    plot_scenario_comparison(subject_df, run_dir / "fig_scenario_comparison.png")
    plot_decision_round(subject_df, run_dir / "fig_decision_round.png")
    plot_alignment_to_ai(subject_df, run_dir / "fig_alignment_to_ai.png")
    plot_prior_group_comparison(subject_df, run_dir / "fig_prior_group_comparison.png")
    plot_confidence_by_mode(subject_df, run_dir / "fig_confidence_by_mode.png")
    plot_main_dashboard(subject_df, run_dir / "fig_main_dashboard.png")

    print("Visualization analysis completed.")
    print(f"Output folder: {run_dir}")
    print(f"Subject-level CSV: {subject_csv}")
    print(f"Summary CSV: {summary_csv}")
    print(f"Confidence subject CSV: {confidence_subject_csv}")
    print(f"Confidence summary CSV: {confidence_summary_csv}")
    print(f"Run summary CSV: {run_info_csv}")
    print(f"Warnings log: {warnings_txt}")
    if args.prior_threshold is not None:
        print(f"Prior threshold override: {args.prior_threshold}")
    if args.prior_label_csv:
        print(f"Prior label override: {args.prior_label_csv}")


if __name__ == "__main__":
    main()
