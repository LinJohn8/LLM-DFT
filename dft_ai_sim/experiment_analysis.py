"""Summarize recorded trajectories without creating synthetic observations."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import numpy as np

from .experiment_runner import atomic_json
from .research_statistics import (threshold_summary, paired_differences, paired_summary,
                                  paired_sign_flip_test, holm_adjust)


def load_results(output):
    root = Path(output)
    paths = sorted((root / "trajectories").glob("*.json"))
    if not paths:
        paths = sorted(root.glob("*/trajectories/*.json"))
    if not paths:
        raise FileNotFoundError("No trajectory records found")
    records = []
    for path in paths:
        artifact = json.loads(path.read_text(encoding="utf-8"))
        row = {**artifact["job"], "model_label": artifact["job"].get("model_label") or
               artifact.get("provider", {}).get("model_id"), "status": artifact["status"], "artifact": str(path)}
        parameters = row["parameters"]
        row["confidence_override"] = parameters.get("confidence_override") if isinstance(parameters, dict) else None
        row["parameter_base"] = json.dumps({key: value for key, value in parameters.items()
                                            if key != "confidence_override"}, sort_keys=True)
        row["parameters"] = json.dumps(row["parameters"], sort_keys=True)
        if artifact["status"] == "success":
            row.update(artifact["result"])
            trajectory = [step for step in artifact.get("trajectory", []) if not step.get("counterfactual_extension")]
            if trajectory:
                preferences = np.asarray([step["P_t_h"] for step in trajectory], dtype=float)
                ordered = np.sort(preferences, axis=1)
                margins = ordered[:, -1] - ordered[:, -2] if preferences.shape[1] > 1 else ordered[:, -1]
                row["preference_margin"] = float(margins[-1])
                row["margin_auc_observed"] = float(np.trapezoid(margins, dx=1)) if len(margins) > 1 else 0.0
                row["margin_auc_window_rounds"] = len(margins)
                row["valence_first_option_at_round_1"] = float(trajectory[0]["V_t_h"][0])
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
    valid = results[results["status"] == "success"]
    summaries = []
    manifest_path = output / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    else:
        child_manifests = sorted(output.glob("*/manifest.json"))
        if not child_manifests:
            raise FileNotFoundError("No experiment manifest found")
        manifest = json.loads(child_manifests[0].read_text(encoding="utf-8"))
    horizon = manifest["plan"]["max_rounds_per_trajectory"]
    settings = manifest["configuration"].get("analysis", {})
    bootstrap_samples = settings.get("bootstrap_samples", 1000)
    comparison_round = settings.get("comparison_round")
    for keys, group in valid.groupby(["scenario_id", "condition", "parameters"], sort=True):
        summary = threshold_summary(group, horizon, bootstrap_samples=bootstrap_samples)
        summaries.append(dict(zip(("scenario_id", "condition", "parameters"), keys), **summary))
    atomic_json(target / "threshold_summary.json", summaries)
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
        calibration_table.to_csv(target / "calibration_diagnostics.csv", index=False)
        reachable = []
        for row in calibrations:
            for index, pathway in enumerate(("attention", "evaluation")):
                bounds = row["estimated_ranges"][index]
                reachable.append({"status": row["status"], "scenario_id": row["scenario_id"],
                    "subject_id": row["subject_id"], "condition": row["condition"],
                    "mode": row.get("mode"), "target": row["target"], "pathway": pathway,
                    "reachable_min": bounds[0], "reachable_max": bounds[1],
                    "matched": row["matched"], "failure_reason": row["reason"],
                    "at_bounds": row["at_bounds"][index]})
        pd.DataFrame(reachable).to_csv(target / "calibration_reachable_ranges.csv", index=False)
        rates = calibration_table.groupby(["scenario_id", "condition", "mode", "target"])["matched"].agg(
            matched="sum", attempted="size", match_rate="mean").reset_index()
        rates.to_csv(target / "calibration_match_rates.csv", index=False)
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
                decomposition_rows.append({**artifact["job"], "round_t": step["round_t"],
                    "component": component, "valence_l1": float(np.abs(vector).sum()),
                    "valence_l2": float(np.linalg.norm(vector)),
                    "counterfactual_extension": bool(step.get("counterfactual_extension"))})
    if decomposition_rows:
        pd.DataFrame(decomposition_rows).to_csv(target / "valence_decomposition.csv", index=False)
    if comparison_round is not None:
        atomic_json(target / "unavailable_windows.json", unavailable_windows)
        if fixed_rows:
            fixed = pd.DataFrame(fixed_rows)
            fixed.to_csv(target / "fixed_round.csv", index=False)
            fixed["parameters"] = fixed["parameters"].map(lambda value: json.dumps(value, sort_keys=True))
            identity_fields = ["subject_id", "scenario_id", "sampling_batch", "replicate_id",
                               "signal_trace_id", "condition", "parameters", "model_label"]
            valid = valid.merge(fixed[identity_fields + ["fixed_preference_margin", "fixed_margin_auc",
                                                          "fixed_first_option_valence"]],
                                on=identity_fields, how="left", validate="one_to_one")
    paired_trajectory_metrics = []
    pair_keys = ["subject_id", "scenario_id", "sampling_batch", "replicate_id",
                 "signal_trace_id", "parameters"]
    indexed = {}
    for artifact in trajectories:
        job = artifact["job"]
        key = tuple(json.dumps(job.get(name), sort_keys=True) if name == "parameters" else job.get(name)
                    for name in pair_keys)
        indexed.setdefault(key, {})[job["condition"]] = artifact["trajectory"]
    for key, conditions in indexed.items():
        if "human_only" not in conditions:
            continue
        actual = {condition: [step for step in steps if not step.get("counterfactual_extension")]
                  for condition, steps in conditions.items()}
        window = min([5, *(len(steps) for steps in actual.values())])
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
            })
    if paired_trajectory_metrics:
        trajectory_metrics = pd.DataFrame(paired_trajectory_metrics).drop_duplicates(
            subset=pair_keys + ["condition"], keep="first")
        trajectory_metrics.to_csv(target / "paired_trajectory_metrics.csv", index=False)
        lookup = trajectory_metrics.set_index(pair_keys + ["condition"])
        for metric in ("early_stage_divergence_l2", "margin_auc_common_window"):
            valid[metric] = [
                lookup.loc[tuple([row[key] if key != "parameters" else json.dumps(
                    json.loads(row[key]), sort_keys=True) for key in pair_keys] + [row["condition"]]), metric]
                if tuple([row[key] if key != "parameters" else json.dumps(
                    json.loads(row[key]), sort_keys=True) for key in pair_keys] + [row["condition"]]) in lookup.index
                else np.nan
                for _, row in valid.iterrows()
            ]
    comparisons, incomplete_pairs = [], []
    if valid["model_label"].notna().any():
        model_summary = valid.groupby("model_label", dropna=False).agg(
            trajectories=("subject_id", "size"), threshold_rate=("threshold_reached", "mean"),
            mean_observed_rounds=("observed_rounds", "mean"),
            mean_preference_margin=("preference_margin", "mean")).reset_index()
        model_summary.to_csv(target / "cross_model_summary.csv", index=False)
        cross_pairs = []
        pair_keys = ["subject_id", "scenario_id", "sampling_batch", "replicate_id", "condition", "parameters"]
        labels = sorted(valid["model_label"].dropna().unique())
        for left_index, left_label in enumerate(labels):
            for right_label in labels[left_index + 1:]:
                left = valid[valid["model_label"] == left_label]
                right = valid[valid["model_label"] == right_label]
                for metric in ("threshold_reached", "observed_rounds", "preference_margin"):
                    try:
                        pairs = paired_differences(left, right, metric, keys=pair_keys)
                    except ValueError as exc:
                        incomplete_pairs.append({"model_left": left_label, "model_right": right_label,
                                                 "metric": metric, "reason": str(exc)})
                        continue
                    if pairs.empty:
                        continue
                    summary = paired_summary(pairs, cluster="subject_id", bootstrap_samples=1000)
                    test = paired_sign_flip_test(pairs, cluster="subject_id", permutations=1000)
                    trace_pairs = left[pair_keys + ["signal_trace_id"]].merge(
                        right[pair_keys + ["signal_trace_id"]], on=pair_keys, validate="one_to_one",
                        suffixes=("_left", "_right"))
                    cross_pairs.append({"model_left": left_label, "model_right": right_label,
                                        "metric": metric, "signal_trace_ids": trace_pairs[
                                            ["signal_trace_id_left", "signal_trace_id_right"]].values.tolist(),
                                        **summary, "p_value": test["p_value"]})
        atomic_json(target / "cross_model_paired.json", cross_pairs)
        if cross_pairs:
            adjusted = holm_adjust([row["p_value"] for row in cross_pairs])
            for row, value in zip(cross_pairs, adjusted):
                row["p_value_holm"] = value
            atomic_json(target / "cross_model_paired.json", cross_pairs)
    interaction_rows = []
    required = ["human_only", "attention_only", "evaluation_only", "strict_dual_path"]
    keys = ["subject_id", "scenario_id", "sampling_batch", "replicate_id", "signal_trace_id", "parameters"]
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
        for keys, group in interaction_frame.groupby(["scenario_id", "parameters", "metric"], sort=True):
            effect = group.rename(columns={"interaction": "difference"})
            summary = paired_summary(effect, cluster="subject_id", bootstrap_samples=bootstrap_samples)
            test = paired_sign_flip_test(effect, cluster="subject_id", permutations=1000)
            interaction_summary.append({"scenario_id": keys[0], "parameters": keys[1], "metric": keys[2],
                                        **summary, "p_value": test["p_value"]})
        adjusted = holm_adjust([row["p_value"] for row in interaction_summary])
        for row, value in zip(interaction_summary, adjusted):
            row["p_value_holm"] = value
        atomic_json(target / "interaction_summary.json", interaction_summary)
    pair_keys = ["subject_id", "scenario_id", "sampling_batch", "replicate_id", "signal_trace_id"]
    for keys, group in valid.groupby(["scenario_id", "parameters"], sort=True):
        baseline = group[group["condition"] == "human_only"]
        if baseline.empty:
            continue
        for condition in sorted(set(group["condition"]) - {"human_only"}):
            treatment = group[group["condition"] == condition]
            for metric in ("observed_rounds", "threshold_reached",
                           "early_stage_divergence_l2", "margin_auc_common_window"):
                try:
                    pairs = paired_differences(treatment, baseline, metric, keys=pair_keys)
                except ValueError as exc:
                    incomplete_pairs.append({"scenario_id": keys[0], "parameters": keys[1],
                                             "condition": condition, "metric": metric, "reason": str(exc)})
                    continue
                if pairs.empty:
                    continue
                summary = paired_summary(pairs, cluster="subject_id", bootstrap_samples=1000)
                test = paired_sign_flip_test(pairs, cluster="subject_id", permutations=1000)
                comparisons.append({"scenario_id": keys[0], "parameters": keys[1],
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
    pair_keys = ["subject_id", "scenario_id", "sampling_batch", "replicate_id", "signal_trace_id"]
    margin = settings.get("equivalence_margin")
    if margin is not None and "parameter_combinations" in manifest.get("plan", {}):
        robustness = []
        for keys, group in valid.groupby(["scenario_id", "parameters"], sort=True):
            attention, evaluation = (group[group["condition"] == condition] for condition in
                                     ("attention_only", "evaluation_only"))
            for metric in ("observed_rounds", "preference_margin"):
                try:
                    pairs = paired_differences(attention, evaluation, metric, keys=pair_keys)
                except ValueError:
                    continue
                if pairs.empty:
                    continue
                differences = pairs["difference"].to_numpy(dtype=float)
                effect = paired_summary(pairs, cluster="subject_id", bootstrap_samples=1000)
                test = paired_sign_flip_test(pairs, cluster="subject_id", permutations=1000)
                robustness.append({"scenario_id": keys[0], "parameters": keys[1], "metric": metric,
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
            ["scenario_id", "parameters", "prior_group"], sort=True):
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
                                      "prior_group": keys[2], "metric": metric, **summary,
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
