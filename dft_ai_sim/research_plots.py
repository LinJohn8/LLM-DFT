"""Plot recorded values and export the exact data used by the plot."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import json

COLORS = {"human_only": "#777777", "attention_only": "#4E79A7", "evaluation_only": "#F28E2B",
          "strict_dual_path": "#59A14F", "full_ai": "#B07AA1", "additional": "#76B7B2",
          "failure": "#E15759", "original_full_ai": "#B07AA1",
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
                rows.append({"round": step["round_t"], "condition": job["condition"],
                             "subject_id": job["subject_id"], "value": float(np.linalg.norm(arr))})
        return pd.DataFrame(rows, columns=["round", "condition", "subject_id", "value"])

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
        save(name, trace_frame(field), line_builder(f"{field} Frobenius norm"))
    coupling_data = trace_frame("M_t_h")
    coupling_data = coupling_data[coupling_data["condition"].isin(
        {"original_full_ai", "strict_dual_path", "decoupled_dual_path", "uniform_dual_path"})]
    save("coupling_comparison", coupling_data, line_builder("Evaluation norm by coupling condition"))
    margins = []
    for artifact in records:
        for step in artifact["trajectory"]:
            preferences = np.sort(np.asarray(step["P_t_h"], dtype=float))
            margins.append({"round": step["round_t"], "condition": artifact["job"]["condition"],
                            "value": float(preferences[-1] - preferences[-2])})
    save("preference_margin", pd.DataFrame(margins), line_builder("Preference margin"))
    intervention_rows = []
    for artifact in records:
        for step in artifact["trajectory"]:
            diagnostic = step.get("intervention_strength")
            if not diagnostic:
                continue
            for pathway in ("attention", "evaluation"):
                intervention_rows.append({"round": step["round_t"],
                    "condition": artifact["job"]["condition"] + "." + pathway,
                    "value": diagnostic[f"{pathway}_l2"],
                    "cumulative": float(diagnostic["cumulative_l2"][0 if pathway == "attention" else 1])})
    save("intervention_strength", pd.DataFrame(intervention_rows),
         line_builder("Deterministic valence perturbation L2"))

    matrices = []
    for artifact in records:
        final = artifact["trajectory"][-1]
        matrices.append({"condition": artifact["job"]["condition"], "round": final["round_t"],
                         "evaluation": np.asarray(final["M_t_h"], dtype=float).tolist()})
    matrix_data = pd.DataFrame([{"condition": r["condition"], "round": r["round"],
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
            save("evaluation_heatmap_" + str(condition), group, heatmap)

    calibration = []
    mechanical = []
    parameter_rows = []
    failures = results[results["status"] != "success"].groupby(["condition", "status"]).size()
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
                calibration.append({"condition": job["condition"], "target": diagnostic["target"],
                                    "phase": phase, "attention": pair[0], "evaluation": pair[1]})
        for item in artifact.get("mechanical") or []:
            for key in ("b0", "b1", "b2", "b3"):
                if f"metrics_{key}" in item:
                    mechanical.append({"round": item["round_t"], "baseline": key,
                                       "value": item[f"metrics_{key}"]["frobenius_distance"]})
        params = job.get("parameters", {})
        if "lambda_h" in params and "beta_0" in params:
            parameter_rows.append({**params, "condition": job["condition"],
                                   "scenario_id": job["scenario_id"], "value": row.get("preference_margin")})
        model_rows.append({"model": job.get("model_label") or job.get("model_id", job.get("signal_trace_id")),
                           "status": artifact["status"], "condition": job["condition"]})
        for signal in artifact.get("signals", []):
            attention = np.asarray(signal["A_t_ai"], dtype=float)
            positive = attention[attention > 0]
            audit = signal.get("llm_audit", {})
            requests = audit.get("requests", [])
            signal_quality.append({"round": signal["round_t"], "condition": job["condition"],
                "confidence": signal["Q_t_ai"], "attention_entropy": -float(np.sum(positive * np.log(positive))),
                "request_count": len(requests), "latency_seconds": sum(
                    request.get("latency_seconds", 0) for request in requests),
                "fallback_used": bool(signal.get("fallback_used", False))})
    def calibration_plot(ax, frame):
        for phase, group in frame.groupby("phase"):
            ax.scatter(group["attention"], group["evaluation"], label=phase)
        ax.set_xlabel("Attention perturbation L2")
        ax.set_ylabel("Evaluation perturbation L2")
        ax.legend()
    save("calibration", pd.DataFrame(calibration), calibration_plot)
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
    save("calibration_reachable_ranges", reachable, reachability_plot)
    def mechanical_plot(ax, frame):
        for label, group in frame.groupby("baseline", sort=True):
            means = group.groupby("round")["value"].mean()
            ax.plot(means.index, means.values, label=label)
        ax.set_xlabel("Round")
        ax.set_ylabel("Frobenius distance from round-specific AI evaluation")
        ax.legend()
    save("mechanical_baselines", pd.DataFrame(mechanical), mechanical_plot)
    decomposition_path = root / "analysis" / "valence_decomposition.csv"
    decomposition = pd.read_csv(decomposition_path) if decomposition_path.exists() else pd.DataFrame()
    save("valence_decomposition", decomposition, lambda ax, f: [
        ax.plot(group["round_t"], group["valence_l2"], label=component,
                color=COLORS.get(component, COLORS["additional"]))
        for component, group in f[~f["counterfactual_extension"]].groupby("component")])
    interaction_summary_path = root / "analysis" / "interaction_summary.json"
    interaction_summary = _read_json_rows(interaction_summary_path) if interaction_summary_path.exists() else pd.DataFrame()
    save("interaction_effects", interaction_summary, lambda ax, f: ax.errorbar(
        np.arange(len(f)), f["mean"],
        yerr=[f["mean"] - f["bootstrap_ci"].map(lambda x: x[0]),
              f["bootstrap_ci"].map(lambda x: x[1]) - f["mean"]], fmt="o",
        color=COLORS["additional"]))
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
        from .research_data import digest
        for key, group in parameter_data.groupby(["scenario_id", "condition"], sort=True):
            save("lambda_beta_phase_" + digest(key)[:12], group, parameter_heatmap)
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
            stratum = (f"{summary['condition']} / {summary['scenario_id']} / "
                       f"{summary['parameters']}")
            if summary.get("model_label"):
                stratum += f" / {summary['model_label']}"
            threshold_rows.extend({"round": point["round"], "survival": point["survival"],
                                   "lower": point.get("survival_ci", [None, None])[0],
                                   "upper": point.get("survival_ci", [None, None])[1],
                                   "condition": summary["condition"], "stratum": stratum}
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
    save("time_to_event", pd.DataFrame(threshold_rows), time_plot)
    save("provider_failures", failure_frame, lambda ax, f: ax.bar(
        f["condition"] + ":" + f["status"], f["count"], color=COLORS["failure"]))
    save("signal_quality", pd.DataFrame(signal_quality), lambda ax, f: [
        ax.plot(group["round"], group["confidence"], label=condition, color=COLORS.get(condition))
        for condition, group in f.groupby("condition")])
    save("cross_model", pd.DataFrame(model_rows), lambda ax, f: ax.bar(
        f.groupby("model")["status"].apply(lambda s: (s == "success").mean()).index,
        f.groupby("model")["status"].apply(lambda s: (s == "success").mean()).values))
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
                 "signal_trace_id", "parameters"]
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
    save("paired_subject_effects", paired_subjects, paired_subject_plot)
    for path in sorted((root / "scenarios").glob("*.json")):
        scenario = json.loads(path.read_text(encoding="utf-8"))
        conflict_rows.append({"scenario_id": scenario["scenario_id"],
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
        by_conflict = paired_subjects.merge(conflict_data[["scenario_id", "conflict_level"]],
                                             on="scenario_id", how="left", validate="many_to_one")
        save("effects_by_task_conflict", by_conflict, lambda ax, frame: [
            ax.scatter(np.full(len(group), index), group["difference"],
                       color=COLORS["additional"], alpha=.7)
            for index, (_, group) in enumerate(frame.groupby(["metric", "conflict_level"], sort=True))])
    return {"generated": generated, "unavailable": sorted(set(unavailable))}
