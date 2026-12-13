"""Statistical summaries for explicitly paired simulation outputs."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pandas as pd

PAIR_KEYS = ("subject_id", "scenario_id", "sampling_batch", "replicate_id", "signal_trace_id")


def paired_differences(left, right, metric, *, keys=PAIR_KEYS, parameter_keys=()):
    keys = list(keys) + list(parameter_keys)
    for frame in (left, right):
        if frame[keys].isna().any().any() or frame.duplicated(keys).any():
            raise ValueError("Pair keys must be complete and unique within each condition")
        if metric not in frame:
            raise ValueError(f"Missing metric {metric}")
    pairs = left[keys + [metric]].merge(right[keys + [metric]], on=keys, how="outer",
                                        validate="one_to_one", indicator=True, suffixes=("_left", "_right"))
    if not pairs["_merge"].eq("both").all():
        raise ValueError("Conditions do not contain identical pair keys")
    pairs["difference"] = (pd.to_numeric(pairs[f"{metric}_left"], errors="raise").astype(float)
                           - pd.to_numeric(pairs[f"{metric}_right"], errors="raise").astype(float))
    if not np.isfinite(pairs["difference"].to_numpy(dtype=float)).all():
        raise ValueError("Paired metric has missing or nonfinite values")
    return pairs.drop(columns="_merge")


def paired_summary(pairs, *, cluster, bootstrap_samples=2000, seed=42, confidence=.95):
    if cluster not in pairs or pairs[cluster].isna().any():
        raise ValueError("An explicit, complete cluster identifier is required")
    if len(pairs) == 0 or bootstrap_samples < 1 or not 0 < confidence < 1:
        raise ValueError("Invalid bootstrap settings or empty pairs")
    values = pairs["difference"].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Paired differences must be finite")
    groups = [group["difference"].to_numpy(dtype=float) for _, group in pairs.groupby(cluster, sort=True)]
    rng = np.random.default_rng(seed)
    bootstrap = []
    for _ in range(bootstrap_samples):
        selected = rng.integers(0, len(groups), size=len(groups))
        bootstrap.append(np.concatenate([groups[index] for index in selected]).mean())
    standard_deviation = float(np.std(values, ddof=1)) if len(values) > 1 else None
    alpha = (1.0 - confidence) / 2
    return {"n_pairs": len(values), "n_clusters": len(groups), "analysis_unit": cluster,
            "mean": float(values.mean()), "median": float(np.median(values)), "std": standard_deviation,
            "quantiles": np.quantile(values, [.05, .25, .75, .95]).tolist(),
            "standardized_mean_difference": float(values.mean() / standard_deviation)
                if standard_deviation and standard_deviation > 0 else None,
            "bootstrap_ci": np.quantile(bootstrap, [alpha, 1 - alpha]).tolist(),
            "bootstrap_seed": seed, "bootstrap_samples": bootstrap_samples}


def threshold_summary(results, horizon, *, cluster="subject_id", bootstrap_samples=1000, seed=42):
    if type(horizon) is not int or horizon <= 0 or not len(results):
        raise ValueError("A positive integer horizon and observations are required")
    allowed = {"threshold_reached", "max_rounds_reached"}
    eligible = results[results["stop_reason"].isin(allowed)].copy()
    if eligible.empty:
        raise ValueError("No eligible threshold or administrative censoring observations")
    if cluster not in eligible or eligible[cluster].isna().any() or bootstrap_samples < 1:
        raise ValueError("Threshold analysis needs complete clusters and positive bootstrap samples")
    rounds = eligible["observed_rounds"].to_numpy(dtype=int)
    if (rounds < 1).any():
        raise ValueError("Observed rounds must be positive")
    reached = eligible["stop_reason"].eq("threshold_reached").to_numpy() & (rounds <= horizon)
    observed = np.minimum(rounds, horizon)
    def estimate(times, events):
        survival = 1.0
        rmst = 0.0
        curve = [{"round": 0, "survival": 1.0, "at_risk": len(times), "events": 0}]
        for t in range(1, horizon + 1):
            rmst += survival
            at_risk = int(np.sum(times >= t))
            event_count = int(np.sum((times == t) & events))
            if at_risk:
                survival *= 1 - event_count / at_risk
            curve.append({"round": t, "survival": survival, "at_risk": at_risk, "events": event_count})
        return rmst, survival, curve

    restricted_mean, survival, curve = estimate(observed, reached)
    identifiers = eligible[cluster].to_numpy()
    unique_clusters = pd.unique(identifiers)
    members = [np.flatnonzero(identifiers == value) for value in unique_clusters]
    rng = np.random.default_rng(seed)
    bootstrap_rate, bootstrap_time, bootstrap_survival = [], [], []
    for _ in range(bootstrap_samples):
        selection = rng.integers(0, len(members), size=len(members))
        selected = np.concatenate([members[index] for index in selection])
        boot_time = observed[selected]
        boot_events = reached[selected]
        rmst, tail, boot_curve = estimate(boot_time, boot_events)
        bootstrap_rate.append(float(boot_events.mean()))
        bootstrap_survival.append([point["survival"] for point in boot_curve])
        if boot_time.max() >= horizon or tail == 0:
            bootstrap_time.append(rmst)
    alpha = .025
    rate_interval = np.quantile(bootstrap_rate, [alpha, 1-alpha]).tolist()
    rmst_interval = np.quantile(bootstrap_time, [alpha, 1-alpha]).tolist() if bootstrap_time else None
    survival_intervals = np.quantile(np.asarray(bootstrap_survival), [alpha, 1-alpha], axis=0)
    for index, point in enumerate(curve):
        point["survival_ci"] = [float(survival_intervals[0, index]),
                                float(survival_intervals[1, index])]
    identifiable = observed.max() >= horizon or survival == 0.0
    hit_rounds = rounds[reached]
    return {"n_eligible": len(eligible), "n_excluded": len(results) - len(eligible),
            "threshold_reached_fraction": float(reached.mean()), "horizon": horizon,
            "threshold_not_reached_fraction": float((~reached).mean()),
            "mean_truncated_observed_rounds": float(observed.mean()),
            "mean_first_hit_round": float(hit_rounds.mean()) if len(hit_rounds) else None,
            "median_first_hit_round": float(np.median(hit_rounds)) if len(hit_rounds) else None,
            "threshold_rate_ci": rate_interval,
            "restricted_mean_observed_time": restricted_mean if identifiable else None,
            "restricted_mean_time_ci": rmst_interval if identifiable else None,
            "bootstrap_clusters": len(members), "bootstrap_samples": bootstrap_samples,
            "bootstrap_seed": seed, "survival_curve": curve}


def interaction(y00, y10, y01, y11):
    return y11 - y10 - y01 + y00


def paired_sign_flip_test(pairs, *, cluster, permutations=10000, seed=42):
    """Two-sided cluster-level sign-flip test of the mean paired difference."""
    if cluster not in pairs or pairs[cluster].isna().any() or pairs.empty or permutations < 1:
        raise ValueError("Nonempty paired observations and complete cluster labels are required")
    groups = [group["difference"].to_numpy(dtype=float) for _, group in pairs.groupby(cluster, sort=True)]
    if any(not np.isfinite(group).all() for group in groups):
        raise ValueError("Differences must be finite")
    sums = np.array([group.sum() for group in groups])
    observed = abs(float(sums.sum()))
    rng = np.random.default_rng(seed)
    extreme = 0
    for _ in range(permutations):
        signs = rng.choice([-1, 1], size=len(groups))
        extreme += abs(float(signs @ sums)) >= observed - 1e-12
    return {"p_value": (extreme + 1) / (permutations + 1), "permutations": permutations,
            "seed": seed, "cluster": cluster, "n_clusters": len(groups)}


def holm_adjust(p_values):
    p = np.asarray(p_values, dtype=float)
    if p.ndim != 1 or not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("P-values must be a finite vector in [0, 1]")
    order = np.argsort(p)
    adjusted = np.empty(len(p))
    adjusted[order] = np.minimum(1.0, np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1)))
    return adjusted.tolist()
