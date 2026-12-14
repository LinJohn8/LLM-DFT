"""Reproducible scenario generation and explicit conflict diagnostics."""
from __future__ import annotations

import numpy as np

from .config import ATTRIBUTE_NAMES, SCENARIO_LIBRARY, get_scenario_matrix
from .research_data import random_stream


def resolve_scenario(spec, seed):
    if isinstance(spec, str):
        return spec, SCENARIO_LIBRARY[spec]
    name = spec["id"]
    seed = spec.get("generation_seed", seed)
    if type(seed) is not int:
        raise ValueError("generation_seed must be an integer")
    options = spec.get("options", ["Option_A", "Option_B", "Option_C"])
    if len(options) < 2 or len(set(options)) != len(options):
        raise ValueError("Scenario requires unique option names")
    if "matrix" in spec:
        matrix = np.asarray(spec["matrix"], dtype=float)
    elif "attribute_tradeoff" in spec or "utility_closeness" in spec:
        if any(spec.get(key) not in {"low", "high"} for key in
               ("attribute_tradeoff", "utility_closeness")):
            raise ValueError("Specify low or high for both independent conflict dimensions")
        rng = random_stream(seed, "orthogonal_scenario", name)
        gap = .025 if spec["utility_closeness"] == "high" else .12
        means = .6 - np.linspace(0, gap, len(options))
        means[0] = means[1] + gap
        if spec["attribute_tradeoff"] == "high":
            direction = rng.permutation([1., -1., 0., 0., 0.])
            matrix = means[:, None] + np.linspace(-.24, .24, len(options))[:, None] * direction
        else:
            offsets = rng.uniform(-.08, .08, len(ATTRIBUTE_NAMES))
            matrix = means[:, None] + offsets - offsets.mean()
    else:
        conflict = spec.get("conflict")
        if conflict not in {"low", "medium", "high"}:
            raise ValueError("Generated scenario needs low, medium or high conflict")
        rng = random_stream(seed, "scenario_generation", name)
        gap = {"low": .30, "medium": .15, "high": .04}[conflict]
        base = np.linspace(gap, -gap, len(options))
        deviations = rng.uniform(-.15, .15, (len(options), len(ATTRIBUTE_NAMES)))
        deviations -= deviations.mean(axis=1, keepdims=True)
        matrix = .5 + base[:, None] + deviations
    if matrix.shape != (len(options), len(ATTRIBUTE_NAMES)) or not np.isfinite(matrix).all() or (
        (matrix < 0) | (matrix > 1)
    ).any():
        raise ValueError("Scenario matrix dimensions or values are invalid")
    scenario = {"attribute_names": ATTRIBUTE_NAMES, "conflict_level": spec.get("conflict", "custom"),
                  "options": [
        {"name": option, "description": option, "profile": dict(zip(ATTRIBUTE_NAMES, values))}
        for option, values in zip(options, matrix)]}
    if "attribute_tradeoff" in spec:
        metrics = conflict_metrics(scenario, [np.full(len(ATTRIBUTE_NAMES), 1 / len(ATTRIBUTE_NAMES))])
        verified = {"attribute_tradeoff": "high" if metrics["attribute_tradeoff_fraction"] >= .8 else "low",
                    "utility_closeness": "high" if metrics["uniform_utility_gap"] <= .05 else "low"}
        if any(spec.get(key) != value for key, value in verified.items()):
            raise ValueError(f"Scenario {name} failed its requested conflict constraints: {metrics}")
        scenario.update(verified, conflict_level="/".join(verified.values()),
                        generation={"seed": seed, "weight_protocol": "uniform", "metrics": metrics})
    return name, scenario


def conflict_metrics(scenario, weights):
    _, _, matrix = get_scenario_matrix(scenario)
    weights = np.asarray(weights, dtype=float)
    if weights.ndim != 2 or weights.shape[1] != matrix.shape[1] or not len(weights):
        raise ValueError("A nonempty matrix of subject attention weights is required")
    left, right = np.triu_indices(len(matrix), k=1)
    differences = matrix[left] - matrix[right]
    tradeoffs = (differences > 1e-10).any(axis=1) & (differences < -1e-10).any(axis=1)
    utilities = weights @ matrix.T
    ordered = np.sort(utilities, axis=1)
    gaps = ordered[:, -1] - ordered[:, -2]
    uniform = np.sort(matrix.mean(axis=1))
    return {"attribute_tradeoff_fraction": float(tradeoffs.mean()),
            "uniform_utility_gap": float(uniform[-1] - uniform[-2]),
            "subject_mean_top_gap": float(gaps.mean()), "subject_min_top_gap": float(gaps.min())}
