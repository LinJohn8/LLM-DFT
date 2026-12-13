from __future__ import annotations

from itertools import combinations

import numpy as np

from .dynamics import update_evaluation


def fixed_reference_solution(initial, reference, weights, beta, round_t):
    initial, reference, weights = map(lambda x: np.asarray(x, dtype=float), (initial, reference, weights))
    coefficients = beta * weights
    if (initial.ndim != 2 or initial.shape != reference.shape or weights.shape != (initial.shape[1],)
            or type(round_t) is not int or round_t < 0 or not np.isfinite(weights).all()
            or (weights < 0).any() or not np.isclose(weights.sum(), 1) or any(
                not np.isfinite(x).all() or np.any((x < 0) | (x > 1))
                for x in (initial, reference, coefficients)
            )):
        raise ValueError("Analytic solution requires fixed, valid inputs and inactive clipping")
    return reference + (1.0 - coefficients) ** round_t * (initial - reference)


def replay_evaluation(initial, weights, references, params, *, enabled=True):
    matrix = np.asarray(initial, dtype=float).copy()
    for w, reference in zip(weights, references, strict=True):
        if enabled:
            matrix = update_evaluation(matrix, reference, w, params)
        yield matrix.copy()


def evaluation_metrics(initial, final, reference, score_weights, choice=None):
    def cosine(x, y):
        denominator = np.linalg.norm(x) * np.linalg.norm(y)
        return float(np.sum(x * y) / denominator) if denominator else None

    start, end = cosine(initial, reference), cosine(final, reference)
    initial_distance = float(np.linalg.norm(initial - reference))
    difference = final - reference
    distance = float(np.linalg.norm(difference))
    scores, ai_scores = final @ score_weights, reference @ score_weights
    agreements = [int(np.sign(scores[i] - scores[j]) == np.sign(ai_scores[i] - ai_scores[j]))
                  for i, j in combinations(range(len(reference)), 2)]
    return {"initial_alignment": start, "final_alignment": end,
            "alignment_change": None if start is None or end is None else end - start,
            "frobenius_distance": distance, "l1_distance": float(np.abs(difference).sum()),
            "normalized_distance_reduction": 1.0 - distance / initial_distance if initial_distance > 0 else None,
            "attribute_difference": np.abs(difference).mean(axis=0),
            "ranking_agreement": float(np.mean(agreements)) if agreements else None,
            "choice_agreement": None if choice is None else bool(np.isclose(ai_scores[choice], max(ai_scores)))}
