"""Summarize recorded trajectories without creating synthetic observations."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import numpy as np
from .mechanical_baseline import evaluation_metrics
from .mechanism_analysis import STRATA, matched_contrasts

from .experiment_runner import atomic_json
from .research_statistics import (threshold_summary, paired_differences, paired_summary,
                                  paired_sign_flip_test, holm_adjust)

PAIR_KEYS = ["subject_id", "scenario_id", "sampling_batch", "replicate_id", "parameters", "model_label", "random_seed"]
CROSS_MODEL_PAIR_KEYS = [key for key in PAIR_KEYS if key != "model_label"]


def _pair_trace_audit(left, right, keys):
    trace_fields = ["signal_trace_id", "signal_schedule_id", "pair_basis"]
    left_trace = left[keys + trace_fields].rename(columns={
        field: field + "_left" for field in trace_fields})
    right_trace = right[keys + trace_fields].rename(columns={
        field: field + "_right" for field in trace_fields})
    joined = left_trace.merge(right_trace, on=keys, how="inner", validate="one_to_one")
    return [{
        "signal_trace_id_left": row["signal_trace_id_left"],
        "signal_trace_id_right": row["signal_trace_id_right"],
        "signal_schedule_id_left": row["signal_schedule_id_left"],
        "signal_schedule_id_right": row["signal_schedule_id_right"],
        "pair_basis_left": row["pair_basis_left"],
        "pair_basis_right": row["pair_basis_right"],
        "same_realized_signal_trace": row["signal_trace_id_left"] == row["signal_trace_id_right"],
        "shared_signal_schedule": row["signal_schedule_id_left"] is not None
            and row["signal_schedule_id_left"] == row["signal_schedule_id_right"],
    } for row in joined.to_dict("records")]


def load_results(output):
    root = Path(output)
    paths = sorted(root.glob("**/trajectories/*.json"))
    if not paths:
        raise FileNotFoundError("No trajectory records found")
    records = []
    for path in paths:
        artifact = json.loads(path.read_text(encoding="utf-8"))
        row = {**artifact["job"], "model_label": artifact["job"].get("model_label") or
               artifact.get("provider", {}).get("model_id"), "status": artifact["status"], "artifact": str(path)}
        parameters = row["parameters"]
        row["random_seed"] = row.get("random_seed", 42)
        row["model_id"] = row.get("model_id") or next(
            (signal.get("model") for signal in artifact.get("signals", []) if signal.get("model")), None)
        row["calibration_target"] = row.get("calibration_target", (artifact.get("calibration") or {}).get("target"))
        row["stop_reason"] = artifact.get("stop_reason", artifact["status"])
        row["execution_mode"] = artifact.get("execution_mode")
        row["confidence_override"] = parameters.get("confidence_override") if isinstance(parameters, dict) else None
        row["parameter_base"] = json.dumps({key: value for key, value in parameters.items()
                                            if key != "confidence_override"}, sort_keys=True)
        row["parameters"] = json.dumps(row["parameters"], sort_keys=True)
        if artifact["status"] == "success":
            row.update(artifact["result"])
            row["subject_id"] = str(artifact["job"]["subject_id"])
            trajectory = [step for step in artifact.get("trajectory", []) if not step.get("counterfactual_extension")]
            if trajectory:
                preferences = np.asarray([step["P_t_h"] for step in trajectory], dtype=float)
                ordered = np.sort(preferences, axis=1)
                margins = ordered[:, -1] - ordered[:, -2] if preferences.shape[1] > 1 else ordered[:, -1]
                row["preference_margin"] = float(margins[-1])
                row["margin_auc_observed"] = float(np.trapezoid(margins, dx=1)) if len(margins) > 1 else 0.0
                row["margin_auc_window_rounds"] = len(margins)
                row["valence_first_option_at_round_1"] = float(trajectory[0]["V_t_h"][0])
                first, last = trajectory[0], trajectory[-1]
                initial_preference = np.asarray(first.get("P0_h", first["P_t_h"]), dtype=float)
                initial_order = np.sort(initial_preference)
                row["initial_preference_margin"] = (
                    float(initial_order[-1] - initial_order[-2]) if len(initial_order) > 1 else float(initial_order[-1]))
                row["final_uncertainty_mean"] = float(np.asarray(last["U_t_h"], dtype=float).mean())
                row["initial_uncertainty_mean"] = float(np.asarray(first.get("U0_h", last["U_t_h"]),
                                                                    dtype=float).mean())
                row["observed_process_noise_l2"] = float(np.linalg.norm(
                    [step["epsilon_t"] for step in trajectory]))
                row["decision_round"] = int(artifact["result"]["decision_round"])
                row["first_hit_round"] = artifact["result"].get("first_hit_round")
                row["observed_rounds"] = int(artifact["result"]["observed_rounds"])
                metrics = evaluation_metrics(
                    np.asarray(first["M0_h"], dtype=float),
                    np.asarray(last["M_t_h"], dtype=float),
                    np.asarray(last["M_t_ai"], dtype=float),
                    np.asarray(first["W0_h"], dtype=float),
                    choice=first["option_names"].index(artifact["result"]["final_choice"]),
                ) if artifact.get("ai_reference_available", True) else {}
                row["initial_evaluation_alignment"] = metrics.get("initial_alignment")
                row["final_evaluation_alignment"] = metrics.get("final_alignment")
                row["evaluation_alignment_change"] = metrics.get("alignment_change")
                row["evaluation_distance_frobenius"] = metrics.get("frobenius_distance")
                row["evaluation_distance_l1"] = metrics.get("l1_distance")
                row["evaluation_normalized_distance_reduction"] = metrics.get("normalized_distance_reduction")
                row["evaluation_ranking_agreement"] = metrics.get("ranking_agreement")
                row["evaluation_choice_agreement"] = metrics.get("choice_agreement")
                if len(trajectory) > 1 and "M_t_ai_model" in trajectory[0]:
                    row["ai_reference_change_l2"] = float(np.linalg.norm(
                        np.asarray(trajectory[-1]["M_t_ai_model"], dtype=float)
                        - np.asarray(trajectory[0]["M_t_ai_model"], dtype=float)))
                else:
                    row["ai_reference_change_l2"] = 0.0
        else:
            row["stop_reason"] = artifact.get("stop_reason", artifact["status"])
        records.append(row)
    return pd.DataFrame(records)


def analyze(output):
    output = Path(output)
    results = load_results(output)
    target = output / "analysis"
    target.mkdir(parents=True, exist_ok=True)
    results.to_csv(target / "subjects.csv", index=False)
    valid = results[results["status"] == "success"].copy()
    summaries = []
    manifest_path = output / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    else:
        child_manifests = sorted(output.glob("**/manifest.json"))
        if not child_manifests:
            raise FileNotFoundError("No experiment manifest found")
        manifest = json.loads(child_manifests[0].read_text(encoding="utf-8"))
    horizon = manifest["plan"]["max_rounds_per_trajectory"]
    settings = manifest["configuration"].get("analysis", {})
    bootstrap_samples = settings.get("bootstrap_samples", 1000)
    comparison_round = settings.get("comparison_round")
    summary_fields = [key for key in STRATA if key in results] + ["condition"]
    for keys, group in valid.groupby(summary_fields, sort=True, dropna=False):
        summary = threshold_summary(group, horizon, bootstrap_samples=bootstrap_samples)
        summaries.append(dict(zip(summary_fields, (None if pd.isna(key) else key for key in keys)), **summary))
    atomic_json(target / "threshold_summary.json", summaries)
    (results.groupby([*summary_fields, "status", "stop_reason"], dropna=False).size().rename("count")
     .reset_index().to_csv(target / "censoring_summary.csv", index=False))
    if manifest["plan"]["experiment"] == "e0":
        reference = manifest.get("historical_reference")
        report = {"reference_available": reference is not None, "comparisons": [],
                  "missing_reference_fields": []}
        if reference is None:
            report["missing_reference_fields"] = [
                "historical configuration", "historical random seed", "historical AI signal trace",
                "historical result artifacts"]
        elif "results" not in reference:
            report["missing_reference_fields"] = ["results"]
        else:
            reference_rows = {str(row["subject_id"]): row for row in reference["results"]}
            for _, row in valid.iterrows():
                previous = reference_rows.get(str(row["subject_id"]))
                if previous is None:
                    continue
                differences = {}
                for metric in ("decision_round", "preference_margin", "max_preference"):
                    if metric in previous and pd.notna(row.get(metric)):
                        differences[metric] = {"historical": previous[metric],
                                               "current": row[metric],
                                               "difference": float(row[metric]) - float(previous[metric])}
                report["comparisons"].append({"subject_id": str(row["subject_id"]),
                                              "scenario_id": row["scenario_id"], "metrics": differences})
        atomic_json(target / "history_difference_report.json", report)
    artifacts = [json.loads(Path(path).read_text(encoding="utf-8")) for path in results["artifact"]]
    trajectories = [artifact for artifact in artifacts
                    if artifact["status"] == "success" and artifact.get("trajectory")]
    calibrations = [{"status": artifact["status"], **artifact["job"], **artifact["calibration"]}
                    for artifact in artifacts if artifact.get("calibration")]
    if calibrations:
        calibration_table = pd.DataFrame(calibrations)
        calibration_table["parameters"] = calibration_table["parameters"].map(lambda value: json.dumps(value, sort_keys=True))
        if "random_seed" not in calibration_table:
            calibration_table["random_seed"] = manifest["configuration"].get("simulation", {}).get("random_seed", 42)
        calibration_table.to_csv(target / "calibration_diagnostics.csv", index=False)
        reachable = []
        for row in calibrations:
            if not row.get("estimated_ranges"):
                continue
            for index, pathway in enumerate(("attention", "evaluation")):
                bounds = row["estimated_ranges"][index]
                reachable.append({"status": row["status"], "scenario_id": row["scenario_id"],
                    "subject_id": row["subject_id"], "condition": row["condition"],
                    "mode": row.get("mode"), "target": row["target"], "pathway": pathway,
                    "reachable_min": bounds[0], "reachable_max": bounds[1],
                    "matched": row["matched"], "failure_reason": row["reason"],
                    "at_bounds": row["at_bounds"][index]})
        pd.DataFrame(reachable).to_csv(target / "calibration_reachable_ranges.csv", index=False)
        rates = calibration_table.groupby([key for key in [*STRATA, "condition", "mode", "target"]
            if key in calibration_table], dropna=False)["matched"].agg(
            matched="sum", attempted="size", match_rate="mean").reset_index()
        rates.to_csv(target / "calibration_match_rates.csv", index=False)
        calibration_units = calibration_table.drop_duplicates(subset=PAIR_KEYS)
        for matched in (True, False):
            label = "matched" if matched else "unmatched"
            calibration_units[calibration_units["matched"] == matched].to_csv(
                target / f"calibration_{label}_samples.csv", index=False)
        fields = [key for key in STRATA if key in calibration_units]
        (calibration_units.groupby(fields, dropna=False)["matched"].agg(planned="size", matched="sum")
         .assign(unmatched=lambda frame: frame["planned"] - frame["matched"])
         .reset_index().to_csv(target / "calibration_summary.csv", index=False))
    fixed_rows, unavailable_windows, mechanical_rows = [], [], []
    for artifact in artifacts:
        if artifact["status"] != "success":
            continue
        job = artifact["job"]
        for entry in artifact.get("mechanical") or []:
            for baseline in ("b0", "b1", "b2", "b3"):
                mechanical_rows.append({
                    **job, "baseline": baseline, "round_t": entry["round_t"],
                    "counterfactual_extension": entry["counterfactual_extension"],
                    "is_decision_round": entry["round_t"] == artifact["result"]["observed_rounds"],
                    **entry[f"metrics_{baseline}"], "b1_analytic_error_l2": entry["b1_analytic_error_l2"],
                    "b2_matches_b3": entry["b2_matches_b3"],
                })
        if comparison_round is None:
            continue
        steps = {step["round_t"]: step for step in artifact.get("trajectory", [])
                 if settings.get("include_extensions", False) or not step.get("counterfactual_extension")}
        if any(index not in steps for index in range(1, comparison_round + 1)):
            unavailable_windows.append({**job, "comparison_round": comparison_round,
                                        "observed_rounds": artifact["result"]["observed_rounds"]})
            continue
        window = [steps[index] for index in range(1, comparison_round + 1)]
        preferences = np.sort(np.asarray([step["P_t_h"] for step in window]), axis=1)
        margins = preferences[:, -1] - preferences[:, -2]
        fixed_rows.append({**job, "comparison_round": comparison_round,
                           "used_extension": bool(window[-1].get("counterfactual_extension")),
                           "fixed_preference_margin": float(margins[-1]),
                           "fixed_margin_auc": float(np.trapezoid(margins)),
                           "fixed_first_option_valence": float(window[-1]["V_t_h"][0])})
    if mechanical_rows:
        pd.DataFrame(mechanical_rows).to_csv(target / "mechanical_comparisons.csv", index=False)
    decomposition_rows = []
    for artifact in trajectories:
        for step in artifact["trajectory"]:
            decomposition = step.get("valence_decomposition")
            if not decomposition:
                continue
            for component, vector in decomposition.items():
                decomposition_rows.extend({**artifact["job"], "round_t": step["round_t"],
                    "component": component, "valence_l1": float(np.abs(vector).sum()),
                    "valence_l2": float(np.linalg.norm(vector)),
                    "option": option, "signed_valence": float(value),
                    "counterfactual_extension": bool(step.get("counterfactual_extension"))}
                    for option, value in zip(step["option_names"], vector, strict=True))
    if decomposition_rows:
        pd.DataFrame(decomposition_rows).to_csv(target / "valence_decomposition.csv", index=False)
    if comparison_round is not None:
        atomic_json(target / "unavailable_windows.json", unavailable_windows)
        if fixed_rows:
            fixed = pd.DataFrame(fixed_rows)
            fixed.to_csv(target / "fixed_round.csv", index=False)
            fixed["parameters"] = fixed["parameters"].map(lambda value: json.dumps(value, sort_keys=True))
            identity_fields = PAIR_KEYS + ["condition"]
            valid = valid.merge(fixed[identity_fields + ["fixed_preference_margin", "fixed_margin_auc",
                                                          "fixed_first_option_valence"]],
                                on=identity_fields, how="left", validate="one_to_one")
    paired_trajectory_metrics = []
    pair_keys = PAIR_KEYS
    indexed = {}
    for artifact in trajectories:
        job = artifact["job"]
        key = tuple(json.dumps(job.get(name), sort_keys=True) if name == "parameters" else job.get(name)
                    for name in pair_keys)
        indexed.setdefault(key, {})[job["condition"]] = {
            "trajectory": artifact["trajectory"], "job": job
        }
    for key, conditions in indexed.items():
        if "human_only" not in conditions:
            continue
        actual = {
            condition: [step for step in value["trajectory"] if not step.get("counterfactual_extension")]
            for condition, value in conditions.items()
        }
        window = comparison_round or min([5, *(len(steps) for steps in actual.values())])
        if window > min(len(steps) for steps in actual.values()):
            unavailable_windows.append({
                **dict(zip(pair_keys, key)), "comparison_round": window,
                "reason": "no common observed window in every condition",
            })
            continue
        if window == 0:
            continue
        baseline = np.asarray([step["P_t_h"] for step in actual["human_only"][:window]], dtype=float)
        for condition, steps in actual.items():
            current = np.asarray([step["P_t_h"] for step in steps[:window]], dtype=float)
            margins = np.diff(np.sort(current, axis=1), axis=1)[:, -1]
            baseline_margins = np.diff(np.sort(baseline, axis=1), axis=1)[:, -1]
            effect = float(np.linalg.norm(current - baseline, axis=1).mean())
            auc = float(np.trapezoid(margins)) if window > 1 else 0.0
            paired_trajectory_metrics.append({
                **dict(zip(pair_keys, key)), "condition": condition, "common_observed_rounds": window,
                "early_stage_divergence_l2": effect, "margin_auc_common_window": auc,
                "margin_auc_human": float(np.trapezoid(baseline_margins)) if window > 1 else 0.0,
                "signal_trace_id": conditions[condition]["job"]["signal_trace_id"],
                "signal_schedule_id": conditions[condition]["job"].get("signal_schedule_id"),
                "pair_basis": conditions[condition]["job"].get("pair_basis"),
            })
    if paired_trajectory_metrics:
        trajectory_metrics = pd.DataFrame(paired_trajectory_metrics)
        trajectory_metrics.to_csv(target / "paired_trajectory_metrics.csv", index=False)
        join_fields = pair_keys + ["condition"]
        valid = valid.merge(trajectory_metrics[join_fields + ["early_stage_divergence_l2",
                            "margin_auc_common_window"]], on=join_fields, how="left", validate="one_to_one")
    matched_contrasts(results, valid, target, atomic_json, bootstrap_samples)
    comparisons, incomplete_pairs, pair_diagnostics = [], [], []
    if valid["model_label"].notna().any():
        model_summary = valid.groupby(summary_fields, dropna=False).agg(
            trajectories=("subject_id", "size"), threshold_rate=("threshold_reached", "mean"),
            mean_observed_rounds=("observed_rounds", "mean"),
            mean_preference_margin=("preference_margin", "mean")).reset_index()
        model_summary.to_csv(target / "cross_model_summary.csv", index=False)
        cross_pairs = []
        pair_keys = CROSS_MODEL_PAIR_KEYS + ["condition"]
        labels = sorted(valid["model_label"].dropna().unique())
        model_strata = [key for key in summary_fields if key not in {"model_id", "model_label"}]
        from itertools import combinations
        for stratum, subset in valid.groupby(model_strata, dropna=False):
            strata = {key: None if pd.isna(value) else value for key, value in zip(model_strata, stratum)}
            for left_label, right_label in combinations(labels, 2):
                left = subset[subset["model_label"] == left_label]
                right = subset[subset["model_label"] == right_label]
                for metric in ("threshold_reached", "observed_rounds", "preference_margin",
                               "initial_preference_margin", "final_uncertainty_mean",
                               "initial_uncertainty_mean", "observed_process_noise_l2",
                               "initial_evaluation_alignment", "final_evaluation_alignment",
                               "evaluation_alignment_change", "evaluation_distance_frobenius",
                               "evaluation_distance_l1", "evaluation_normalized_distance_reduction",
                               "evaluation_ranking_agreement", "evaluation_choice_agreement"):
                    try:
                        pairs = paired_differences(left, right, metric, keys=pair_keys)
                    except ValueError as exc:
                        incomplete_pairs.append({**strata, "model_left": left_label, "model_right": right_label,
                                                 "metric": metric, "reason": str(exc)})
                        continue
                    if pairs.empty:
                        continue
                    summary = paired_summary(pairs, cluster="subject_id", bootstrap_samples=1000)
                    test = paired_sign_flip_test(pairs, cluster="subject_id", permutations=1000)
                    trace_pairs = _pair_trace_audit(left, right, pair_keys)
                    cross_pairs.append({**strata, "model_left": left_label, "model_right": right_label,
                                        "metric": metric, "signal_trace_audit": trace_pairs,
                                        **summary, "p_value": test["p_value"]})
        atomic_json(target / "cross_model_paired.json", cross_pairs)
        if cross_pairs:
            adjusted = holm_adjust([row["p_value"] for row in cross_pairs])
            for row, value in zip(cross_pairs, adjusted):
                row["p_value_holm"] = value
            atomic_json(target / "cross_model_paired.json", cross_pairs)
    interaction_rows = []
    required = ["human_only", "attention_only", "evaluation_only", "strict_dual_path"]
    keys = PAIR_KEYS
    for metric in ("threshold_reached", "observed_rounds", "valence_first_option_at_round_1",
                   "early_stage_divergence_l2", "margin_auc_common_window", "fixed_preference_margin",
                   "fixed_margin_auc", "fixed_first_option_valence"):
        if metric not in valid or valid[metric].isna().all():
            continue
        subset = valid[valid["condition"].isin(required)]
        if subset.empty or subset.duplicated(keys + ["condition"]).any():
            continue
        pivot = subset.pivot(index=keys, columns="condition", values=metric)
        if not set(required).issubset(pivot.columns):
            continue
        pivot = pivot.dropna(subset=required)
        if not len(pivot):
            continue
        values = pivot[required].astype(float)
        interaction = values["strict_dual_path"] - values["attention_only"] - values["evaluation_only"] + values["human_only"]
        for key, value in interaction.items():
            interaction_rows.append({**dict(zip(keys, key)), "metric": metric, "interaction": float(value)})
    if interaction_rows:
        interaction_frame = pd.DataFrame(interaction_rows)
        interaction_frame.to_csv(target / "interactions.csv", index=False)
        interaction_summary = []
        for keys, group in interaction_frame.groupby(
                ["scenario_id", "parameters", "metric", "model_label"], sort=True, dropna=False):
            effect = group.rename(columns={"interaction": "difference"})
            summary = paired_summary(effect, cluster="subject_id", bootstrap_samples=bootstrap_samples)
            test = paired_sign_flip_test(effect, cluster="subject_id", permutations=1000)
            interaction_summary.append({"scenario_id": keys[0], "parameters": keys[1], "metric": keys[2],
                                        "model_label": None if pd.isna(keys[3]) else keys[3],
                                        **summary, "p_value": test["p_value"]})
        adjusted = holm_adjust([row["p_value"] for row in interaction_summary])
        for row, value in zip(interaction_summary, adjusted):
            row["p_value_holm"] = value
        atomic_json(target / "interaction_summary.json", interaction_summary)
    for keys, group in valid.groupby(["scenario_id", "parameters", "model_label"], sort=True, dropna=False):
        baseline = group[group["condition"] == "human_only"]
        if baseline.empty:
            continue
        for condition in sorted(set(group["condition"]) - {"human_only"}):
            treatment = group[group["condition"] == condition]
            for metric in ("observed_rounds", "threshold_reached", "preference_margin",
                           "initial_preference_margin", "final_uncertainty_mean",
                           "initial_uncertainty_mean", "observed_process_noise_l2",
                           "initial_evaluation_alignment", "final_evaluation_alignment",
                           "evaluation_alignment_change", "evaluation_distance_frobenius",
                           "evaluation_distance_l1", "evaluation_normalized_distance_reduction",
                           "evaluation_ranking_agreement", "evaluation_choice_agreement",
                           "early_stage_divergence_l2", "margin_auc_common_window"):
                try:
                    paired = treatment.merge(baseline, on=PAIR_KEYS, how="inner",
                                             validate="one_to_one", suffixes=("_treatment", "_baseline"))
                    if paired.empty:
                        continue
                    pair_diagnostics.extend(_pair_trace_audit(treatment, baseline, PAIR_KEYS))
                    pairs = pd.DataFrame({**{key: paired[key] for key in PAIR_KEYS},
                        metric + "_left": paired[metric + "_treatment"],
                        metric + "_right": paired[metric + "_baseline"]})
                    pairs["difference"] = (
                        pd.to_numeric(pairs[metric + "_left"], errors="raise").astype(float)
                        - pd.to_numeric(pairs[metric + "_right"], errors="raise").astype(float)
                    )
                    pairs = pairs[np.isfinite(pairs["difference"])]
                except ValueError as exc:
                    incomplete_pairs.append({"scenario_id": keys[0], "parameters": keys[1],
                                             "condition": condition, "metric": metric, "reason": str(exc)})
                    continue
                if pairs.empty:
                    continue
                summary = paired_summary(pairs, cluster="subject_id", bootstrap_samples=1000)
                test = paired_sign_flip_test(pairs, cluster="subject_id", permutations=1000)
                comparisons.append({"scenario_id": keys[0], "parameters": keys[1],
                                    "model_label": None if pd.isna(keys[2]) else keys[2],
                                    "condition": condition, "reference": "human_only", "metric": metric,
                                    **summary, "p_value": test["p_value"]})
    if comparisons:
        adjusted = holm_adjust([row["p_value"] for row in comparisons])
        for row, p_value in zip(comparisons, adjusted):
            row["p_value_holm"] = p_value
        atomic_json(target / "paired_comparisons.json", comparisons)
    if valid["confidence_override"].notna().any():
        confidence_rows = []
        pair_keys = ["subject_id", "scenario_id", "sampling_batch", "replicate_id",
                     "signal_trace_id", "condition", "parameter_base"]
        for keys, group in valid.dropna(subset=["confidence_override"]).groupby(
            ["scenario_id", "condition", "parameter_base"], sort=True):
            levels = sorted(group["confidence_override"].unique())
            if len(levels) < 2:
                continue
            baseline = group[group["confidence_override"] == levels[0]]
            for level in levels[1:]:
                treatment = group[group["confidence_override"] == level]
                for metric in ("threshold_reached", "preference_margin", "early_stage_divergence_l2"):
                    try:
                        pairs = paired_differences(treatment, baseline, metric, keys=pair_keys)
                    except ValueError as exc:
                        incomplete_pairs.append({"scenario_id": keys[0], "condition": keys[1],
                            "parameter_base": keys[2], "confidence": level, "metric": metric, "reason": str(exc)})
                        continue
                    if pairs.empty:
                        continue
                    summary = paired_summary(pairs, cluster="subject_id", bootstrap_samples=1000)
                    test = paired_sign_flip_test(pairs, cluster="subject_id", permutations=1000)
                    confidence_rows.append({"scenario_id": keys[0], "condition": keys[1],
                        "parameter_base": keys[2], "confidence_reference": levels[0],
                        "confidence": level, "metric": metric, **summary, "p_value": test["p_value"]})
        if confidence_rows:
            adjusted = holm_adjust([row["p_value"] for row in confidence_rows])
            for row, value in zip(confidence_rows, adjusted):
                row["p_value_holm"] = value
        atomic_json(target / "confidence_scan.json", confidence_rows)
    atomic_json(target / "incomplete_pairs.json", incomplete_pairs)
    atomic_json(target / "signal_pair_diagnostics.json", pair_diagnostics)
    margin = settings.get("equivalence_margin")
    if margin is not None and "parameter_combinations" in manifest.get("plan", {}):
        robustness = []
        for keys, group in valid.groupby(["scenario_id", "parameters", "model_label"], sort=True, dropna=False):
            attention, evaluation = (group[group["condition"] == condition] for condition in
                                     ("attention_only", "evaluation_only"))
            for metric in ("observed_rounds", "preference_margin", "initial_preference_margin",
                           "evaluation_alignment_change", "final_uncertainty_mean"):
                try:
                    paired = attention.merge(evaluation, on=PAIR_KEYS, how="inner",
                                             validate="one_to_one", suffixes=("_attention", "_evaluation"))
                except ValueError:
                    continue
                if paired.empty:
                    continue
                pairs = pd.DataFrame({**{key: paired[key] for key in PAIR_KEYS},
                    metric + "_left": paired[metric + "_attention"],
                    metric + "_right": paired[metric + "_evaluation"]})
                pairs["difference"] = (
                    pd.to_numeric(pairs[metric + "_left"], errors="raise").astype(float)
                    - pd.to_numeric(pairs[metric + "_right"], errors="raise").astype(float)
                )
                pairs = pairs[np.isfinite(pairs["difference"])]
                if pairs.empty:
                    continue
                differences = pairs["difference"].to_numpy(dtype=float)
                effect = paired_summary(pairs, cluster="subject_id", bootstrap_samples=1000)
                test = paired_sign_flip_test(pairs, cluster="subject_id", permutations=1000)
                robustness.append({"scenario_id": keys[0], "parameters": keys[1],
                    "model_label": None if pd.isna(keys[2]) else keys[2], "metric": metric,
                    "n_pairs": len(differences), "difference_mean": float(differences.mean()),
                    "result_reversal_fraction": float(np.mean(differences > 0)),
                    "near_equivalent_fraction": float(np.mean(np.abs(differences) <= margin)),
                    "equivalence_margin": margin, **effect, "p_value": test["p_value"]})
        if robustness:
            adjusted = holm_adjust([row["p_value"] for row in robustness])
            for row, value in zip(robustness, adjusted):
                row["p_value_holm"] = value
        atomic_json(target / "robustness_regions.json", robustness)
    if "prior_group" in valid:
        prior_effects = []
        for keys, group in valid.dropna(subset=["prior_group"]).groupby(
            ["scenario_id", "parameters", "prior_group", "model_label", "random_seed"], sort=True, dropna=False):
            attention = group[group["condition"] == "attention_only"]
            evaluation = group[group["condition"] == "evaluation_only"]
            for metric in ("observed_rounds", "preference_margin", "early_stage_divergence_l2"):
                try:
                    pairs = paired_differences(attention, evaluation, metric,
                                              keys=pair_keys + ["prior_group"])
                except ValueError:
                    continue
                if pairs.empty:
                    continue
                summary = paired_summary(pairs, cluster="subject_id", bootstrap_samples=1000)
                test = paired_sign_flip_test(pairs, cluster="subject_id", permutations=1000)
                prior_effects.append({"scenario_id": keys[0], "parameters": keys[1],
                                      "prior_group": keys[2], "model_label": None if pd.isna(keys[3]) else keys[3],
                                      "random_seed": keys[4], "metric": metric, **summary,
                                      "p_value": test["p_value"]})
        if prior_effects:
            adjusted = holm_adjust([row["p_value"] for row in prior_effects])
            for row, value in zip(prior_effects, adjusted):
                row["p_value_holm"] = value
        atomic_json(target / "prior_group_effects.json", prior_effects)
    return {"records": len(results), "success": len(valid), "failure": len(results) - len(valid),
            "analysis_dir": str(target)}


def plot_thresholds(output):
    from .research_plots import plot_lines
    output = Path(output)
    path = output / "analysis" / "threshold_summary.json"
    if not path.exists():
        raise FileNotFoundError("Run analysis before plotting")
    summaries = json.loads(path.read_text(encoding="utf-8"))
    if not summaries:
        raise ValueError("No successful threshold data available")
    # One figure per scenario and parameter condition keeps groups comparable.
    grouped = {}
    for item in summaries:
        key = (item["scenario_id"], item["parameters"])
        grouped.setdefault(key, []).extend(
            {"round": point["round"], "survival": point["survival"], "condition": item["condition"]}
            for point in item["survival_curve"])
    from .research_data import digest
    paths = []
    for key, rows in grouped.items():
        path = output / "plots" / ("threshold_" + digest(key)[:12] + ".png")
        paths.append(str(plot_lines(pd.DataFrame(rows), x="round", y="survival", group="condition", output=path)))
    return paths
