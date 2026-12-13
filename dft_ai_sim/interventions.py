from __future__ import annotations

from dataclasses import dataclass, replace
from math import isfinite

import numpy as np

from .dynamics import compute_valence, update_cognitive_state


@dataclass(frozen=True)
class InterventionInput:
    weights: np.ndarray
    evaluation: np.ndarray
    attention: np.ndarray
    reference: np.ndarray
    confidence: float
    comparison: np.ndarray


def valence_perturbations(w, w0, m, a, ref, q, params, c, baseline, comparisons, *, removal=True):
    def valence(flags):
        weights, evaluation, _ = update_cognitive_state(w, w0, m, a, ref, q, params, mechanisms=flags)
        return compute_valence(c, evaluation, weights, np.zeros(len(m)))

    base = valence(baseline)
    deltas = [(base - valence(flags)) if removal else (valence(flags) - base) for flags in comparisons]
    result = {}
    for key, delta in zip(("attention", "evaluation"), deltas):
        norm = float(np.linalg.norm(delta))
        result.update({f"{key}_delta": delta, f"{key}_l1": float(np.abs(delta).sum()),
                       f"{key}_l2": norm, f"{key}_direction": delta / norm if norm > 1e-14 else None})
    left, right = result["attention_direction"], result["evaluation_direction"]
    result["cosine"] = None if left is None or right is None else float(np.clip(left @ right, -1, 1))
    return result


def initial_perturbations(case: InterventionInput, params):
    return valence_perturbations(
        case.weights, case.weights, case.evaluation, case.attention, case.reference, case.confidence,
        params, case.comparison, (False, False, False), ((True, False, False), (False, True, False)),
        removal=False,
    )


def cumulative_strength(case, params, signals, mechanism):
    """Sum same-state pathway removal effects over a fixed signal window."""
    flags = (mechanism == "attention", mechanism == "evaluation", False)
    w, m = case.weights, case.evaluation
    strength = 0.0
    for signal in signals:
        args = (w, case.weights, m, signal["A_t_ai"], signal["M_t_ai"], signal["Q_t_ai"], params)
        w_next, m_next, _ = update_cognitive_state(*args, mechanisms=flags)
        w_base, m_base, _ = update_cognitive_state(*args, mechanisms=(False, False, False))
        strength += float(np.linalg.norm(case.comparison @ (m_next @ w_next - m_base @ w_base)))
        w, m = w_next, m_next
    return strength


def calibrate(cases, params, *, target=None, fixed_attention=None, fixed_evaluation=None,
              lambda_bounds=(0.0, 1.0), beta_bounds=(0.0, 1.0),
              absolute_tolerance=1e-6, relative_tolerance=0.01, grid_size=33, sequences=None):
    """Match mean subject L2 strength using bounded grid and local interval refinement."""
    cases = tuple(cases)
    if sequences is not None and (len(sequences) != len(cases) or not sequences
            or not len(sequences[0]) or any(len(trace) != len(sequences[0]) for trace in sequences)):
        raise ValueError("Cumulative calibration requires equal, nonempty fixed signal windows")
    if not cases or sum(x is not None for x in (target, fixed_attention, fixed_evaluation)) != 1:
        raise ValueError("Specify one target or fixed pathway parameter and at least one case")
    if type(grid_size) is not int or grid_size < 3 or any(
        not isfinite(x) or x < 0 for x in (absolute_tolerance, relative_tolerance)
    ):
        raise ValueError("Invalid calibration search settings")
    for case in cases:
        w, m, a, ref, c = (np.asarray(value, dtype=float) for value in
                            (case.weights, case.evaluation, case.attention, case.reference, case.comparison))
        if (w.ndim != 1 or m.ndim != 2 or w.size == 0 or m.shape[1] != w.size or a.shape != w.shape
                or ref.shape != m.shape or c.shape != (m.shape[0], m.shape[0])
                or not all(np.isfinite(value).all() for value in (w, m, a, ref, c))
                or not np.isfinite(case.confidence) or not 0 <= case.confidence <= 1
                or (w < 0).any() or (a < 0).any() or not np.isclose(w.sum(), 1)
                or not np.isclose(a.sum(), 1) or ((m < 0) | (m > 1)).any()
                or ((ref < 0) | (ref > 1)).any()):
            raise ValueError("Invalid calibration case")
    grids = []
    for bounds, fixed in ((lambda_bounds, fixed_attention), (beta_bounds, fixed_evaluation)):
        lo, hi = bounds
        if not 0 <= lo < hi <= 1 or (fixed is not None and not lo <= fixed <= hi):
            raise ValueError("Calibration parameter outside bounds [0, 1]")
        grids.append(np.linspace(lo, hi, grid_size))
    if target is not None and (not isfinite(target) or target <= 0):
        raise ValueError("Target strength must be finite and strictly positive")

    def strength(path, value):
        name = ("lambda_h", "beta_0")[path]
        flags = ((True, False, False), (False, True, False))[path]
        tuned = replace(params, **{name: float(value)})
        if sequences is not None:
            pathway = ("attention", "evaluation")[path]
            return float(np.mean([cumulative_strength(case, tuned, trace, pathway)
                                  for case, trace in zip(cases, sequences, strict=True)]))
        distances = []
        for case in cases:
            arguments = (case.weights, case.weights, case.evaluation, case.attention, case.reference, case.confidence, tuned)
            w, m, _ = update_cognitive_state(*arguments, mechanisms=flags)
            base_w, base_m, _ = update_cognitive_state(*arguments, mechanisms=(False, False, False))
            distances.append(np.linalg.norm(case.comparison @ (m @ w - base_m @ base_w)))
        return float(np.mean(distances))

    sampled = [[strength(i, value) for value in grid] for i, grid in enumerate(grids)]
    ranges = [[min(row), max(row)] for row in sampled]
    common = [max(row[0] for row in ranges), min(row[1] for row in ranges)]
    fixed_values = (fixed_attention, fixed_evaluation)
    if target is None:
        fixed_path = 0 if fixed_attention is not None else 1
        target = strength(fixed_path, fixed_values[fixed_path])
    tolerance = max(absolute_tolerance, relative_tolerance * target)
    parameters, achieved = [], []
    for i, (grid, values, fixed) in enumerate(zip(grids, sampled, fixed_values)):
        if fixed is not None:
            parameters.append(fixed)
            achieved.append(strength(i, fixed))
            continue
        errors = np.abs(np.asarray(values) - target)
        best = int(np.argmin(errors))
        candidates = [(float(errors[best]), float(grid[best]), values[best])]
        # Refine every sampled crossing and every local minimum of target error.
        intervals = {(j, j + 1) for j in range(len(grid) - 1) if (values[j] - target) * (values[j + 1] - target) < 0}
        intervals |= {(max(0, j - 1), min(len(grid) - 1, j + 1)) for j in range(len(grid))
                      if errors[j] <= errors[max(0, j - 1)] and errors[j] <= errors[min(len(grid) - 1, j + 1)]
                      and (errors[j] < errors[max(0, j - 1)] or errors[j] < errors[min(len(grid) - 1, j + 1)])}
        for left, right in sorted(intervals):
            lo, hi = float(grid[left]), float(grid[right])
            for _ in range(32):
                a, b = lo + (hi - lo) / 3, hi - (hi - lo) / 3
                if abs(strength(i, a) - target) <= abs(strength(i, b) - target):
                    hi = b
                else:
                    lo = a
            parameter = (lo + hi) / 2
            value = strength(i, parameter)
            candidates.append((abs(value - target), parameter, value))
        _, parameter, value = min(candidates)
        parameters.append(parameter)
        achieved.append(value)
    errors = [abs(value - target) for value in achieved]
    if target <= 1e-14 or min(max(row) for row in sampled) <= 1e-14:
        reason = "degenerate_signal"
    elif min(achieved) <= 1e-14 or max(errors) > tolerance:
        reason = "target_outside_estimated_range" if target < common[0] or target > common[1] else "tolerance_exceeded"
    else:
        reason = None
    return {"lambda_h": parameters[0], "beta_0": parameters[1], "target": target,
            "mode": "initial_valence_l2" if sequences is None else "cumulative_valence_l2",
            "comparison_rounds": 1 if sequences is None else len(sequences[0]),
            "achieved": achieved, "absolute_errors": errors,
            "relative_errors": [error / target for error in errors] if target > 0 else None,
            "estimated_ranges": ranges, "estimated_common_range": common if common[0] <= common[1] else None,
            "at_bounds": [bool(np.isclose(p, g[0]) or np.isclose(p, g[-1])) for p, g in zip(parameters, grids)],
            "matched": reason is None, "reason": reason, "n_subjects": len(cases)}


def decompose_valence(c, m, w, m_new, w_new):
    dm, dw = m_new - m, w_new - w
    return {"attention": c @ (m @ dw), "evaluation": c @ (dm @ w), "cross": c @ (dm @ dw)}
