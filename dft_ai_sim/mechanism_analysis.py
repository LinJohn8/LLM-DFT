"""Estimate signed, matched contrasts from observed trajectories."""
from __future__ import annotations

from itertools import combinations, product

import pandas as pd

from .research_statistics import holm_adjust, paired_sign_flip_test, paired_summary

STRATA = ["model_id", "model_label", "scenario_id", "conflict_level", "parameters", "calibration_target",
          "prior_group", "sampling_batch", "replicate_id", "random_seed"]
METRICS = ("preference_margin", "fixed_preference_margin", "valence_first_option_at_round_1",
           "fixed_first_option_valence", "margin_auc_common_window", "fixed_margin_auc",
           "early_stage_divergence_l2", "ai_reference_change_l2", "threshold_reached", "observed_rounds")


def contrast_definitions(conditions):
    dynamic = {"strict_dual_path": 1, "attention_only": -1, "evaluation_only": -1, "human_only": 1}
    frozen = {"decoupled_dual_path": 1, "attention_only": -1, "frozen_evaluation_only": -1, "human_only": 1}
    definitions = {"interaction_dynamic": dynamic, "interaction_frozen": frozen}
    delta = dict(dynamic)
    for condition, weight in frozen.items():
        delta[condition] = delta.get(condition, 0) - weight
    definitions["interaction_difference"] = {key: value for key, value in delta.items() if value}
    for name, left, right in (
        ("strict_vs_decoupled", "strict_dual_path", "decoupled_dual_path"),
        ("strict_vs_original", "strict_dual_path", "original_full_ai"),
        ("strict_vs_evaluation", "strict_dual_path", "evaluation_only"),
        ("decoupled_vs_evaluation", "decoupled_dual_path", "evaluation_only"),
        ("dynamic_vs_fixed_feedback", "strict_dual_path", "strict_dual_path_feedback_fixed"),
        ("dynamic_vs_feedback_off", "strict_dual_path", "strict_dual_path_feedback_off"),
        ("noise_on_vs_off", "strict_dual_path", "strict_dual_path_noise_off"),
        ("fixed_reference_vs_dynamic_evaluation", "dynamic_attention_fixed_evaluation", "strict_dual_path"),
        ("attention_vs_evaluation_before", "uncalibrated_attention_only", "uncalibrated_evaluation_only"),
        ("attention_vs_evaluation_after", "calibrated_attention_only", "calibrated_evaluation_only"),
        ("attention_after_vs_before", "calibrated_attention_only", "uncalibrated_attention_only"),
        ("evaluation_after_vs_before", "calibrated_evaluation_only", "uncalibrated_evaluation_only"),
    ):
        definitions[name] = {left: 1, right: -1}
    for order in (1, 2, 3):
        for factors in combinations(range(3), order):
            name = "factorial_" + "_".join(("attention", "evaluation", "uncertainty")[i] for i in factors)
            definitions[name] = {"factor_" + "".join(map(str, bits)):
                product_sign(bits, factors) / (2 ** (3 - order)) for bits in product((0, 1), repeat=3)}
    return {key: weights for key, weights in definitions.items() if set(weights) <= conditions
            and (key != "interaction_difference" or set(dynamic) | set(frozen) <= conditions)}


def product_sign(bits, factors):
    return (-1) ** sum(bits[i] == 0 for i in factors)


def matched_contrasts(results, valid, target, atomic_json, bootstrap_samples):
    key_fields = [key for key in STRATA if key in results]
    strata = [*key_fields, "subject_id"]
    successes = valid.set_index("artifact")
    definitions = contrast_definitions(set(results["condition"]))
    rows, missing, summary = [], [], []
    for _, group in results.groupby(strata, sort=False, dropna=False):
        planned_rows = group.set_index("condition")
        if not planned_rows.index.is_unique:
            raise ValueError("Repeated subject-condition key in matched contrast analysis")
        identity = {key: None if pd.isna(group.iloc[0][key]) else group.iloc[0][key] for key in strata}
        for name, weights in definitions.items():
            needed = set(weights)
            if name == "interaction_difference":
                needed |= {"attention_only", "human_only"}
            if name.startswith(("attention_", "evaluation_")):
                needed |= {"calibrated_attention_only", "calibrated_evaluation_only"}
            if not needed.intersection(planned_rows.index):
                continue
            failures = {condition: (planned_rows.loc[condition, "stop_reason"]
                        if condition in planned_rows.index else "condition_missing")
                        for condition in sorted(needed) if condition not in planned_rows.index
                        or planned_rows.loc[condition, "status"] != "success"}
            if failures:
                missing.append({**identity, "contrast": name, "reasons": failures})
                continue
            if name.startswith("interaction_") or name.startswith("factorial_"):
                schedules = planned_rows.loc[list(needed), "signal_schedule_id"]
                if schedules.isna().any() or schedules.nunique() != 1:
                    missing.append({**identity, "contrast": name, "reasons": {"schedule": "common signal schedule required"}})
                    continue
            measures = successes.loc[planned_rows.loc[sorted(needed), "artifact"]].set_index("condition")
            for metric in METRICS:
                if metric not in measures or measures.loc[list(needed), metric].isna().any():
                    missing.append({**identity, "contrast": name, "metric": metric,
                                    "reasons": {"metric": "no common observed or configured comparison window"}})
                    continue
                rows.append({**identity, "contrast": name, "metric": metric,
                             "difference": sum(weight * float(measures.loc[condition, metric])
                                               for condition, weight in weights.items())})
    effects = pd.DataFrame(rows, columns=[*strata, "contrast", "metric", "difference"])
    for keys, group in effects.groupby([*key_fields, "contrast", "metric"], sort=False, dropna=False):
        identity = {key: None if pd.isna(value) else value
                    for key, value in zip([*key_fields, "contrast", "metric"], keys)}
        summary.append({**identity, **paired_summary(group, cluster="subject_id", bootstrap_samples=bootstrap_samples),
                        **paired_sign_flip_test(group, cluster="subject_id", permutations=1000),
                        "condition_weights": definitions[identity["contrast"]]})
    for row, adjusted in zip(summary, holm_adjust([row["p_value"] for row in summary])):
        row["p_value_holm"] = adjusted
    if not definitions:
        return
    for name in ("interaction_dynamic", "interaction_frozen", "interaction_difference"):
        effects[effects["contrast"] == name].to_csv(target / f"{name}.csv", index=False)
    effects[effects["contrast"].str.startswith("factorial_", na=False)].to_csv(target / "factorial_effects.csv", index=False)
    effects.to_csv(target / "mechanism_paired_differences.csv", index=False)
    atomic_json(target / "mechanism_contrasts.json", summary)
    atomic_json(target / "mechanism_missing_pairs.json", missing)
    atomic_json(target / "coupling_paired_effects.json", [row for row in summary if
                row["contrast"].startswith(("strict_", "decoupled_", "dynamic_", "noise_"))])
    atomic_json(target / "calibration_before_after_effects.json", [row for row in summary if
                row["contrast"].startswith(("attention_", "evaluation_"))])
