"""Plot recorded values and export the exact data used by the plot."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import json
from .mechanism_analysis import STRATA
from .research_data import digest

COLORS = {"human_only": "#777777", "attention_only": "#4E79A7", "evaluation_only": "#F28E2B",
          "strict_dual_path": "#59A14F", "full_ai": "#B07AA1", "additional": "#76B7B2",
          "failure": "#E15759", "original_full_ai": "#B07AA1",
          "dynamic_attention_fixed_evaluation": "#E15759",
          "decoupled_dual_path": "#76B7B2", "uniform_dual_path": "#E15759"}


def _read_json_rows(path):
    return pd.DataFrame(json.loads(Path(path).read_text(encoding="utf-8")))


def plot_lines(data, *, x, y, group, output, xlabel=None, ylabel=None):
    frame = pd.read_csv(data) if isinstance(data, (str, Path)) else data.copy()
    missing = {x, y, group} - set(frame.columns)
    if missing or frame.empty:
        raise ValueError(f"No usable plotting data, missing columns: {sorted(missing)}")
    frame[x] = pd.to_numeric(frame[x], errors="raise")
    frame[y] = pd.to_numeric(frame[y], errors="raise")
    if frame[[x, y, group]].isna().any().any() or not np.isfinite(frame[[x, y]].to_numpy()).all():
        raise ValueError("Plot data contains missing or nonfinite values")
    output = Path(output)
    if output.suffix.lower() not in {".pdf", ".svg", ".png"}:
        raise ValueError("Plot format must be PDF, SVG, or PNG")
    output.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots()
    for label, subset in frame.groupby(group, sort=True):
        subset = subset.sort_values(x)
        ax.plot(subset[x], subset[y], label=str(label), color=COLORS.get(str(label)))
    ax.set_xlabel(xlabel or x)
    ax.set_ylabel(ylabel or y)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output, dpi=300)
    plt.close(fig)
    frame.to_csv(output.with_suffix(".csv"), index=False)
    return output


def plot_experiment(output, formats=("png", "pdf", "svg")):
    """Generate every diagnostic supported by the recorded fields."""
    from .experiment_analysis import load_results

    root = Path(output)
    results = load_results(root)
    successes = results[results["status"] == "success"]
    if successes.empty:
        raise ValueError("No successful trajectories available for plotting")
    artifacts = [json.loads(Path(path).read_text(encoding="utf-8")) for path in results["artifact"]]
    records = [artifact for artifact in artifacts
               if artifact["status"] == "success" and artifact.get("trajectory")]
    plot_dir = root / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)
    generated, unavailable = [], []
    index = []

    def dimensions(job):
        return {**{key: job.get(key) for key in STRATA},
                "parameters": json.dumps(job["parameters"], sort_keys=True)}

    def stratified_save(name, frame, builder, *, within=()):
        if frame.empty:
            save(name, frame, builder)
            return
        keys = [key for key in STRATA if key in frame and key not in within]
        groups = list(frame.groupby(keys, sort=False, dropna=False)) if keys else [((), frame)]
        for values, group in groups:
            stratum = {key: None if pd.isna(value) else value for key, value in zip(keys, values)}
            basename = f"{name}_{digest(stratum)[:12]}" if len(groups) > 1 else name
            index.append({"plot": basename, "stratum": stratum})
            save(basename, group, builder)

    def save(name, frame, builder):
        if frame.empty:
            unavailable.append(name)
            return
        csv_path = plot_dir / f"{name}.csv"
        frame.to_csv(csv_path, index=False)
        for extension in formats:
            if extension not in {"png", "pdf", "svg"}:
                raise ValueError(f"Unsupported plot format: {extension}")
            path = plot_dir / f"{name}.{extension}"
            fig, ax = plt.subplots()
            builder(ax, frame)
            fig.tight_layout()
            fig.savefig(path, dpi=300)
            plt.close(fig)
            generated.append(str(path))

    def trace_frame(field):
        rows = []
        for artifact in records:
            for step in artifact["trajectory"]:
                value = step.get(field)
                if value is None:
                    continue
                arr = np.asarray(value, dtype=float)
                job = artifact["job"]
                rows.append({**dimensions(job), "round": step["round_t"], "condition": job["condition"],
                             "subject_id": job["subject_id"], "value": float(np.linalg.norm(arr))})
        return pd.DataFrame(rows, columns=[*STRATA, "round", "condition", "subject_id", "value"])

    def line_builder(ylabel):
        def build(ax, frame):
            for label, group in frame.groupby("condition", sort=True):
                mean = group.groupby("round")["value"].mean()
                ax.plot(mean.index, mean.values, label=label, color=COLORS.get(label))
            ax.set_xlabel("Round")
            ax.set_ylabel(ylabel)
            ax.legend()
        return build

    # Raw trajectory norms remain comparable within a variable and do not imply alignment.
    for field, name in (("W_t_h", "attention"), ("M_t_h", "evaluation"),
                        ("U_t_h", "uncertainty"), ("S_t_h", "feedback"),
                        ("V_t_h", "valence"), ("P_t_h", "preference")):
        stratified_save(name, trace_frame(field), line_builder(f"{field} Frobenius norm"))
        component_rows = []
        for artifact in records:
            job = artifact["job"]
            for step in artifact["trajectory"]:
                if step.get("counterfactual_extension"):
                    continue
                tensor = np.asarray(step[field])
                for coordinate, value in np.ndenumerate(tensor):
                    if field == "W_t_h":
                        component = step["attribute_names"][coordinate[0]]
                    elif field in {"M_t_h", "U_t_h"}:
                        component = f"{step['option_names'][coordinate[0]]} / {step['attribute_names'][coordinate[1]]}"
                    elif field == "S_t_h":
                        component = f"{step['option_names'][coordinate[0]]} / {step['option_names'][coordinate[1]]}"
                    else:
                        component = step["option_names"][coordinate[0]]
                    component_rows.append({**dimensions(job), "condition": job["condition"], "round": step["round_t"],
                        "subject_id": job["subject_id"], "component": component, "value": float(value)})
        frame = pd.DataFrame(component_rows)
        if not frame.empty:
            frame["condition"] = frame["condition"] + " / " + frame["component"]
        stratified_save(name + "_components", frame, line_builder(field))
    coupling_data = trace_frame("M_t_h")
    coupling_data = coupling_data[coupling_data["condition"].isin(
        {"original_full_ai", "strict_dual_path", "decoupled_dual_path", "uniform_dual_path"})]
    stratified_save("coupling_comparison", coupling_data, line_builder("Evaluation norm by coupling condition"))
    margins = []
    for artifact in records:
        for step in artifact["trajectory"]:
            preferences = np.sort(np.asarray(step["P_t_h"], dtype=float))
            margins.append({**dimensions(artifact["job"]), "round": step["round_t"], "condition": artifact["job"]["condition"],
                            "value": float(preferences[-1] - preferences[-2])})
    stratified_save("preference_margin", pd.DataFrame(margins), line_builder("Preference margin"))
    uncertainty_rows, stability_rows = [], []
    for artifact in records:
        job = artifact["job"]
        for step in artifact["trajectory"]:
            if step.get("counterfactual_extension"):
                continue
            base = {**dimensions(job), "round": step["round_t"], "subject_id": job["subject_id"]}
            uncertainty_rows.extend({**base, "condition": job["condition"] + " / " + component,
                                     "value": float(np.mean(values))} for component, values in
                                    {**step.get("uncertainty_components", {}), "mean_U": step["U_t_h"]}.items())
            if "feedback_spectral_radius" in step:
                stability_rows.append({**base, "condition": job["condition"], "value": step["feedback_spectral_radius"]})
    stratified_save("uncertainty_terms", pd.DataFrame(uncertainty_rows), line_builder("Mean weighted term"))
    stratified_save("feedback_spectral_radius", pd.DataFrame(stability_rows), line_builder("Spectral radius"))
    intervention_rows = []
    for artifact in records:
        for step in artifact["trajectory"]:
            diagnostic = step.get("intervention_strength")
            if not diagnostic:
                continue
            for pathway in ("attention", "evaluation"):
                intervention_rows.append({**dimensions(artifact["job"]), "round": step["round_t"],
                    "condition": artifact["job"]["condition"] + "." + pathway,
                    "value": diagnostic[f"{pathway}_l2"],
                    "cumulative": float(diagnostic["cumulative_l2"][0 if pathway == "attention" else 1])})
    stratified_save("intervention_strength", pd.DataFrame(intervention_rows),
         line_builder("Deterministic valence perturbation L2"))

    matrices = []
    for artifact in records:
        final = artifact["trajectory"][-1]
        matrices.append({**dimensions(artifact["job"]), "condition": artifact["job"]["condition"], "round": final["round_t"],
                         "evaluation": np.asarray(final["M_t_h"], dtype=float).tolist()})
    matrix_data = pd.DataFrame([{**{key: r[key] for key in STRATA}, "condition": r["condition"], "round": r["round"],
                                 "row": i, "column": j, "value": value}
                                for r in matrices for i, row in enumerate(r["evaluation"])
                                for j, value in enumerate(row)])
    def heatmap(ax, frame):
        values = frame.groupby(["row", "column"])["value"].mean().unstack().to_numpy()
        image = ax.imshow(values, vmin=0, vmax=1, aspect="auto", cmap="viridis")
        ax.set_xlabel("Attribute")
        ax.set_ylabel("Option")
        ax.figure.colorbar(image, ax=ax)
    if len(matrix_data):
        for condition, group in matrix_data.groupby("condition", sort=True):
            stratified_save("evaluation_heatmap_" + str(condition), group, heatmap)

    calibration = []
    mechanical = []
    parameter_rows = []
    failures = results[results["status"] != "success"].groupby(
        [key for key in STRATA if key in results] + ["condition", "status"], dropna=False).size()
    failure_frame = failures.rename("count").reset_index() if len(failures) else pd.DataFrame()
    conflict_rows = []
    model_rows = []
    signal_quality = []
    for row, artifact in zip(results.to_dict("records"), artifacts, strict=True):
        job = artifact["job"]
        diagnostic = artifact.get("calibration")
        if diagnostic and "initial_before_mean_l2" in diagnostic:
            for phase in ("before", "after"):
                pair = diagnostic[f"initial_{phase}_mean_l2"]
                if pair is None:
                    continue
                calibration.append({**dimensions(job), "condition": job["condition"], "target": diagnostic["target"],
                                    "phase": phase, "attention": pair[0], "evaluation": pair[1]})
        for item in artifact.get("mechanical") or []:
            for key in ("b0", "b1", "b2", "b3"):
                if f"metrics_{key}" in item:
                    mechanical.append({**dimensions(job), "condition": job["condition"], "round": item["round_t"], "baseline": key,
                                       "value": item[f"metrics_{key}"]["frobenius_distance"]})
        params = job.get("parameters", {})
        if "lambda_h" in params and "beta_0" in params:
            parameter_rows.append({**dimensions(job), **params, "condition": job["condition"],
                                   "subject_id": job["subject_id"], "value": row.get("preference_margin"),
                                   "observed_rounds": row.get("observed_rounds")})
        model_rows.append({**dimensions(job), "model": row.get("model_label") or row.get("model_id") or "offline",
                           "status": artifact["status"], "condition": job["condition"]})
        for signal in artifact.get("signals", []) if artifact.get("ai_reference_available", True) else []:
            attention = np.asarray(signal["A_t_ai"], dtype=float)
            positive = attention[attention > 0]
            audit = signal.get("llm_audit", {})
            requests = audit.get("requests", [])
            signal_quality.append({**dimensions(job), "round": signal["round_t"], "condition": job["condition"],
                "confidence": signal["Q_t_ai"], "attention_entropy": -float(np.sum(positive * np.log(positive))),
                "request_count": len(requests), "latency_seconds": sum(
                    request.get("request_latency", request.get("latency_seconds", 0)) for request in requests),
                "fallback_used": bool(signal.get("fallback_used", False))})
    def calibration_plot(ax, frame):
        for phase, group in frame.groupby("phase"):
            ax.scatter(group["attention"], group["evaluation"], label=phase)
        ax.set_xlabel("Attention perturbation L2")
        ax.set_ylabel("Evaluation perturbation L2")
        ax.legend()
    stratified_save("calibration", pd.DataFrame(calibration), calibration_plot)
    reachable_path = root / "analysis" / "calibration_reachable_ranges.csv"
    reachable = pd.read_csv(reachable_path) if reachable_path.exists() else pd.DataFrame()
    def reachability_plot(ax, frame):
        for pathway, group in frame.groupby("pathway"):
            centers = (group["reachable_min"] + group["reachable_max"]) / 2
            half_widths = (group["reachable_max"] - group["reachable_min"]) / 2
            ax.errorbar(np.arange(len(group)), centers, yerr=half_widths, fmt="o", label=pathway)
        ax.set_ylabel("Reachable L2 strength")
        ax.set_xlabel("Calibration case")
        ax.legend()
    stratified_save("calibration_reachable_ranges", reachable, reachability_plot)
    def mechanical_plot(ax, frame):
        for label, group in frame.groupby("baseline", sort=True):
            means = group.groupby("round")["value"].mean()
            ax.plot(means.index, means.values, label=label)
        ax.set_xlabel("Round")
        ax.set_ylabel("Frobenius distance from round-specific AI evaluation")
        ax.legend()
    stratified_save("mechanical_baselines", pd.DataFrame(mechanical), mechanical_plot)
    decomposition_path = root / "analysis" / "valence_decomposition.csv"
    decomposition = pd.read_csv(decomposition_path) if decomposition_path.exists() else pd.DataFrame()
    stratified_save("valence_decomposition", decomposition, lambda ax, f: [
        ax.scatter(group["round_t"], group["signed_valence"], label=component,
                color=COLORS.get(component, COLORS["additional"]))
        for component, group in f[~f["counterfactual_extension"]].groupby(["condition", "option", "component"])])
    interaction_summary_path = root / "analysis" / "interaction_summary.json"
    interaction_summary = _read_json_rows(interaction_summary_path) if interaction_summary_path.exists() else pd.DataFrame()
    save("interaction_effects", interaction_summary, lambda ax, f: ax.errorbar(
        np.arange(len(f)), f["mean"],
        yerr=[f["mean"] - f["bootstrap_ci"].map(lambda x: x[0]),
              f["bootstrap_ci"].map(lambda x: x[1]) - f["mean"]], fmt="o",
        color=COLORS["additional"]))
    contrasts_path = root / "analysis" / "mechanism_contrasts.json"
    if contrasts_path.exists():
        contrasts = _read_json_rows(contrasts_path)
        if not contrasts.empty:
            def effects_plot(ax, frame):
                order = np.arange(len(frame))
                ax.errorbar(order, frame["mean"], yerr=np.maximum(0, [
                    frame["mean"] - frame["bootstrap_ci"].map(lambda x: x[0]),
                    frame["bootstrap_ci"].map(lambda x: x[1]) - frame["mean"]]), fmt="o", color=COLORS["additional"])
                ax.axhline(0, color=COLORS["human_only"])
                ax.set_xticks(order, frame["contrast"] + " / " + frame["metric"], rotation=90)
            stratified_save("mechanism_contrasts", contrasts, effects_plot)
    if parameter_rows:
        parameter_data = pd.DataFrame(parameter_rows).dropna(subset=["value"])
        def parameter_heatmap(ax, frame):
            grouped = frame.groupby(["lambda_h", "beta_0"])["value"].mean().unstack()
            image = ax.imshow(grouped.to_numpy(), aspect="auto", origin="lower", cmap="coolwarm")
            ax.set_xticks(range(len(grouped.columns)), labels=grouped.columns)
            ax.set_yticks(range(len(grouped.index)), labels=grouped.index)
            ax.set_xlabel("beta")
            ax.set_ylabel("lambda")
            ax.figure.colorbar(image, ax=ax)
        for condition, group in parameter_data.groupby("condition", sort=True):
            group = group.assign(parameters=group["parameters"].map(lambda value: json.dumps(
                {key: item for key, item in json.loads(value).items() if key not in {"lambda_h", "beta_0"}}, sort_keys=True)))
            stratified_save("lambda_beta_phase_" + condition, group, parameter_heatmap)
        manifests = sorted(root.glob("**/manifest.json"))
        settings = json.loads(manifests[0].read_text(encoding="utf-8"))["configuration"].get("analysis", {}) if manifests else {}
        key_fields = [*STRATA, "subject_id", "lambda_h", "beta_0"]
        attention = parameter_data[parameter_data["condition"] == "attention_only"]
        evaluation = parameter_data[parameter_data["condition"] == "evaluation_only"]
        paired = attention.merge(evaluation, on=key_fields, validate="one_to_one", suffixes=("_a", "_e"))
        for metric, direction, threshold in (("value", 1, "equivalence_margin"),
                                              ("observed_rounds", -1, "rounds_equivalence_margin")):
            if paired.empty or threshold not in settings:
                continue
            frame = paired.assign(value=direction * (paired[f"{metric}_a"] - paired[f"{metric}_e"]),
                                  metric_direction=direction, equivalence_margin=settings[threshold])
            frame["parameters"] = frame["parameters"].map(lambda value: json.dumps(
                {key: item for key, item in json.loads(value).items() if key not in {"lambda_h", "beta_0"}}, sort_keys=True))
            def superiority(ax, values):
                from matplotlib.colors import ListedColormap
                from matplotlib.patches import Patch
                cells = values.groupby(["lambda_h", "beta_0"])["value"].mean().unstack()
                margin = values["equivalence_margin"].iloc[0]
                categories = np.where(cells > margin, 1, np.where(cells < -margin, -1, 0)).astype(float)
                categories[cells.isna()] = np.nan
                colors = [COLORS["evaluation_only"], COLORS["human_only"], COLORS["attention_only"]]
                ax.imshow(categories, vmin=-1.5, vmax=1.5, origin="lower", aspect="auto", cmap=ListedColormap(colors))
                ax.set_xticks(range(len(cells.columns)), cells.columns)
                ax.set_yticks(range(len(cells.index)), cells.index)
                ax.set(xlabel="beta", ylabel="lambda")
                ax.legend(handles=[Patch(color=color, label=label) for color, label in zip(colors,
                    ("Evaluation", "Practical equivalence", "Attention"))])
            stratified_save("lambda_beta_relative_" + ("preference_margin" if metric == "value" else metric),
                            frame, superiority)
        if parameter_data.empty:
            unavailable.append("lambda_beta_phase")
    else:
        unavailable.append("lambda_beta_phase")
    save("paired_effects", _read_json_rows(root / "analysis" / "paired_comparisons.json")
         if (root / "analysis" / "paired_comparisons.json").exists() else pd.DataFrame(),
         lambda ax, f: ax.errorbar(np.arange(len(f)), f["mean"],
             yerr=[f["mean"] - f["bootstrap_ci"].map(lambda x: x[0]),
                   f["bootstrap_ci"].map(lambda x: x[1]) - f["mean"]], fmt="o"))
    threshold_path = root / "analysis" / "threshold_summary.json"
    threshold_rows = []
    if threshold_path.exists():
        for summary in json.loads(threshold_path.read_text(encoding="utf-8")):
            threshold_rows.extend({"round": point["round"], "survival": point["survival"],
                                   "lower": point.get("survival_ci", [None, None])[0],
                                   "upper": point.get("survival_ci", [None, None])[1],
                                   "condition": summary["condition"], "stratum": summary["condition"],
                                   **{key: summary.get(key) for key in STRATA}}
                                  for point in summary["survival_curve"])
    def time_plot(ax, frame):
        for stratum, group in frame.groupby("stratum", sort=True):
            group = group.sort_values("round")
            condition = group["condition"].iloc[0]
            ax.plot(group["round"], group["survival"], label=stratum, color=COLORS.get(condition))
            if group["lower"].notna().all() and group["upper"].notna().all():
                ax.fill_between(group["round"], group["lower"], group["upper"],
                                color=COLORS.get(condition), alpha=.16)
        ax.set_xlabel("Round")
        ax.set_ylabel("Probability threshold not yet reached")
        ax.legend()
    stratified_save("time_to_event", pd.DataFrame(threshold_rows), time_plot)
    stratified_save("provider_failures", failure_frame, lambda ax, f: ax.bar(
        f["condition"] + ":" + f["status"], f["count"], color=COLORS["failure"]))
    stratified_save("signal_quality", pd.DataFrame(signal_quality), lambda ax, f: [
        ax.scatter(group["round"], group["confidence"], label=condition, color=COLORS.get(condition))
        for condition, group in f.groupby("condition")])
    def model_plot(ax, frame):
        rates = frame.assign(success=frame["status"] == "success").groupby(["model", "condition"])["success"].mean()
        ax.bar([" / ".join(key) for key in rates.index], rates.values)
        ax.tick_params(axis="x", labelrotation=90)
    stratified_save("cross_model", pd.DataFrame(model_rows), model_plot, within=("model_id", "model_label"))
    cross_pair_path = root / "analysis" / "cross_model_paired.json"
    cross_pair_data = _read_json_rows(cross_pair_path) if cross_pair_path.exists() else pd.DataFrame()
    save("cross_model_effects", cross_pair_data, lambda ax, f: ax.errorbar(
        np.arange(len(f)), f["mean"],
        yerr=[f["mean"] - f["bootstrap_ci"].map(lambda x: x[0]),
              f["bootstrap_ci"].map(lambda x: x[1]) - f["mean"]], fmt="o"))
    confidence_path = root / "analysis" / "confidence_scan.json"
    confidence_data = _read_json_rows(confidence_path) if confidence_path.exists() else pd.DataFrame()
    save("confidence_sensitivity", confidence_data, lambda ax, f: [
        ax.plot(group["confidence"], group["mean"], marker="o",
                label=f"{condition} / {metric}")
        for (condition, metric), group in f.groupby(["condition", "metric"])])
    valid_results = results[results["status"] == "success"].copy()
    pair_keys = ["subject_id", "scenario_id", "sampling_batch", "replicate_id",
                 "signal_trace_id", "parameters", "random_seed"]
    paired_rows = []
    strata = ["scenario_id", "parameters", "model_label"]
    for (scenario_id, parameters, model_label), group in valid_results.groupby(strata, sort=True, dropna=False):
        human = group[group["condition"] == "human_only"]
        for condition, treatment in group[group["condition"] != "human_only"].groupby("condition", sort=True):
            paired = treatment.merge(human, on=pair_keys, how="inner", validate="one_to_one",
                                     suffixes=("_treatment", "_human"))
            for metric in ("preference_margin", "observed_rounds"):
                treatment_col, human_col = f"{metric}_treatment", f"{metric}_human"
                if treatment_col not in paired or human_col not in paired:
                    continue
                for _, row in paired.dropna(subset=[treatment_col, human_col]).iterrows():
                    paired_rows.append({"scenario_id": scenario_id, "parameters": parameters,
                        "model_label": model_label,
                        **{key: row.get(key, row.get(key + "_treatment")) for key in STRATA
                           if key not in {"scenario_id", "parameters", "model_label"}},
                        "condition": condition, "subject_id": row["subject_id"],
                        "metric": metric, "difference": float(row[treatment_col] - row[human_col])})
    paired_subjects = pd.DataFrame(paired_rows)
    def paired_subject_plot(ax, frame):
        groups = list(frame.groupby(["scenario_id", "parameters", "model_label", "metric", "condition"],
                                    sort=True, dropna=False))
        labels = []
        for index, ((scenario, parameters, model, metric, condition), group) in enumerate(groups):
            ax.scatter(np.full(len(group), index), group["difference"],
                       color=COLORS.get(condition, COLORS["additional"]), alpha=.7)
            model_text = f"\n{model}" if pd.notna(model) else ""
            labels.append(f"{scenario}{model_text}\n{parameters}\n{metric}\n{condition}")
        ax.axhline(0, color="#777777", linewidth=1)
        ax.set_xticks(range(len(groups)), labels, rotation=90)
        ax.set_ylabel("Paired difference from Human Only")
    stratified_save("paired_subject_effects", paired_subjects, paired_subject_plot)
    for path in sorted(root.glob("**/scenarios/*.json")):
        scenario = json.loads(path.read_text(encoding="utf-8"))
        conflict_rows.append({"scenario_id": scenario["scenario_id"], "random_seed": scenario.get("random_seed", 42),
                              "conflict_level": scenario["definition"].get("conflict_level", "registered"),
                              **scenario.get("conflict_metrics", {})})
    conflict_data = pd.DataFrame(conflict_rows)
    def conflict_plot(ax, frame):
        metrics = ["attribute_tradeoff_fraction", "uniform_utility_gap",
                   "subject_mean_top_gap", "subject_min_top_gap"]
        x = np.arange(len(frame))
        width = .8 / len(metrics)
        for index, metric in enumerate(metrics):
            if metric in frame:
                ax.bar(x + index * width, frame[metric], width=width, label=metric.replace("_", " "))
        ax.set_xticks(x + width * (len(metrics) - 1) / 2,
                      frame["conflict_level"].astype(str) + "\n" + frame["scenario_id"].astype(str))
        ax.legend()
    save("task_conflicts", conflict_data, conflict_plot)
    if len(paired_subjects) and len(conflict_data):
        by_conflict = paired_subjects.drop(columns="conflict_level").merge(
            conflict_data[["scenario_id", "random_seed", "conflict_level"]].drop_duplicates(),
            on=["scenario_id", "random_seed"], how="left", validate="many_to_one")
        stratified_save("effects_by_task_conflict", by_conflict, lambda ax, frame: [
            ax.scatter(np.full(len(group), index), group["difference"],
                       color=COLORS["additional"], alpha=.7)
            for index, (_, group) in enumerate(frame.groupby(["metric", "conflict_level"], sort=True))])
    usage_path = root / "token_usage_by_request.jsonl"
    if usage_path.is_file() and usage_path.stat().st_size:
        request_rows = pd.read_json(usage_path, lines=True)
        def bars(ax, frame):
            labels = frame["model_label"].astype(str) + " / " + frame["generation_mode"].astype(str)
            ax.barh(labels, frame["value"], color=COLORS["attention_only"])
            ax.set_xlabel(frame["metric"].iloc[0])
        runtime = []
        from .usage_reports import totals
        request_keys = [key for key in ("experiment_id", "scenario_id", "condition", "random_seed",
                        "sampling_batch", "replicate_id", "parameters", "calibration_target", "model_label",
                        "model_id", "generation_mode") if key in request_rows]
        for key in request_keys:
            if key == "parameters":
                request_rows[key] = request_rows[key].map(lambda value: json.dumps(value, sort_keys=True))
        metrics = ("total_tokens", "request_count", "mean_round_trip_ms", "invalid_json_share_of_completed_attempts",
                   "validation_success_share_of_completed_attempts", "repair_share_of_validated_attempts",
                   "mean_local_output_tokens_per_wall_second")
        for group, frame in request_rows.groupby(request_keys, dropna=False):
            summary = totals(frame.astype(object).where(frame.notna(), None).to_dict("records"))
            runtime.extend({**dict(zip(request_keys, group)), "metric": metric, "value": summary[metric]}
                           for metric in metrics if summary[metric] is not None)
        runtime = pd.DataFrame(runtime)
        if not runtime.empty:
            strata = [key for key in request_keys if key not in {"model_id", "model_label", "generation_mode"}] + ["metric"]
            for group, frame in runtime.groupby(strata, dropna=False):
                stratum = {key: None if pd.isna(value) else value for key, value in zip(strata, group)}
                name = f"request_{stratum['metric']}_{digest(stratum)[:12]}"
                index.append({"plot": name, "stratum": stratum})
                save(name, frame, bars)
    signal_rows = []
    for artifact in artifacts:
        if artifact["status"] != "success" or not artifact.get("ai_reference_available", True):
            continue
        job = artifact["job"]
        for signal in artifact.get("signals", artifact.get("signal_records", [])):
            base = signal.get("llm_audit", {}).get("validated_signal", signal)
            for key in ("A_t_ai", "M_t_ai", "Q_t_ai"):
                for coordinate, value in np.ndenumerate(np.asarray(base[key])):
                    signal_rows.append({**dimensions(job), "subject_id": job["subject_id"], "condition": job["condition"],
                        "signal": key, "coordinate": str(coordinate), "value": value})
    if signal_rows:
        signal_frame = pd.DataFrame(signal_rows)
        units = [column for column in signal_frame.columns if column != "value"]
        signal_frame = signal_frame.groupby(units, dropna=False, as_index=False)["value"].mean()
        def signal_distribution(ax, frame):
            for index_, ((signal, condition), group) in enumerate(frame.groupby(["signal", "condition"])):
                ax.hist(group["value"], bins=np.linspace(0, 1, 21), histtype="step",
                        color=list(dict.fromkeys(COLORS.values()))[index_ % 7], label=f"{signal} / {condition}")
            ax.set_xlabel("Validated signal value (per-subject mean by coordinate)")
            ax.legend(fontsize=7)
        stratified_save("validated_signal_distribution", signal_frame, signal_distribution)
    pd.DataFrame(index).to_csv(plot_dir / "strata.csv", index=False)
    return {"generated": generated, "unavailable": sorted(set(unavailable))}
