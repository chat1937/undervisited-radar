"""Fit the breakout model from the competition kit's practice snapshots."""

import argparse
import json
import math
from pathlib import Path

from main import (
    DISCOUNTS,
    ELIGIBLE_LIMIT,
    IDEAL_GAINS,
    PICK_LIMIT,
    game_features,
    platform_drift,
    probability,
    rank_games,
)


RIDGE_GRID = (0.5, 1.0, 2.0, 4.0, 8.0)
SLOPE_SHRINKAGE_GRID = (14.0, 30.0)
SCORE_BARS = (0.2, 0.4, 0.6)


def load_cases(examples):
    cases = []
    for path in sorted((examples / "input").glob("*.in")):
        if path.stem == "ex1":
            continue
        reference = examples / "reference" / path.with_suffix(".out").name
        truth = json.loads(reference.read_text(encoding="utf-8"))["breakouts"]
        games = json.loads(path.read_text(encoding="utf-8"))["games"]
        cases.append((path.stem, games, set(truth)))
    return cases


def training_rows(cases, slope_shrinkage):
    rows = []
    for _, games, truth in cases:
        drift = platform_drift(games)
        rows.extend(
            (game_features(game, drift, slope_shrinkage=slope_shrinkage), game["id"] in truth)
            for game in games
            if game["visits"] < ELIGIBLE_LIMIT
        )
    return rows


def solve(matrix, rhs):
    """Solve the positive definite Newton system by elimination."""
    size = len(rhs)
    for col in range(size):
        for row in range(col + 1, size):
            ratio = matrix[row][col] / matrix[col][col]
            rhs[row] -= ratio * rhs[col]
            for index in range(col + 1, size):
                matrix[row][index] -= ratio * matrix[col][index]
    solution = [0.0] * size
    for row in reversed(range(size)):
        tail = sum(matrix[row][col] * solution[col] for col in range(row + 1, size))
        solution[row] = (rhs[row] - tail) / matrix[row][row]
    return solution


def objective(rows, weights, ridge):
    loss = 0.0
    for features, positive in rows:
        logit = sum(value * weight for value, weight in zip(features, weights))
        error = -logit if positive else logit
        loss += max(0, error) + math.log1p(math.exp(-abs(error)))
    return loss + ridge / 2 * sum(weight * weight for weight in weights[1:])


def fit(rows, ridge):
    size = len(rows[0][0])
    positives = sum(positive for _, positive in rows)
    weights = [math.log((positives + 0.5) / (len(rows) - positives + 0.5))]
    weights.extend([0.0] * (size - 1))

    for _ in range(40):
        gradient = [0.0] + [ridge * weight for weight in weights[1:]]
        curvature = [[0.0] * size for _ in weights]
        for features, positive in rows:
            prediction = probability(features, weights)
            residual = prediction - positive
            variance = prediction * (1 - prediction)
            for i, value in enumerate(features):
                gradient[i] += residual * value
                scaled = variance * value
                for j in range(i + 1):
                    curvature[i][j] += scaled * features[j]

        for i in range(size):
            for j in range(i):
                curvature[j][i] = curvature[i][j]
            if i:
                curvature[i][i] += ridge

        step = solve(curvature, gradient)
        if max(map(abs, step)) < 1e-7:
            break
        current_loss = objective(rows, weights, ridge)
        scale = 1.0
        while scale > 1e-7:
            proposal = [weight - scale * delta for weight, delta in zip(weights, step)]
            if objective(rows, proposal, ridge) < current_loss:
                weights = proposal
                break
            scale /= 2
        else:
            break
    return weights


def score(ranked, truth):
    if not ranked:
        return float(not truth)
    earned = sum(discount for game_id, discount in zip(ranked, DISCOUNTS) if game_id in truth)
    ideal_length = max(len(ranked), min(len(truth), PICK_LIMIT))
    return earned / IDEAL_GAINS[ideal_length]


def validate(cases, ridge, slope_shrinkage):
    scores = []
    for index, (_, games, truth) in enumerate(cases):
        training = cases[:index] + cases[index + 1:]
        weights = fit(training_rows(training, slope_shrinkage), ridge)
        ranked = rank_games(games, weights, slope_shrinkage=slope_shrinkage)
        scores.append(score(ranked, truth))
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kit", type=Path, help="path to the read-only competition kit")
    args = parser.parse_args()
    cases = load_cases(args.kit / "examples")
    print("shrinkage  ridge   pass counts at 0.2/0.4/0.6   mean    "
          + "   ".join(name for name, _, _ in cases), flush=True)
    results = []
    for slope_shrinkage in SLOPE_SHRINKAGE_GRID:
        for ridge in RIDGE_GRID:
            scores = validate(cases, ridge, slope_shrinkage)
            passes = [sum(value >= bar for value in scores) for bar in SCORE_BARS]
            average = sum(scores) / len(scores)
            results.append((passes[1], sum(passes), average, ridge, slope_shrinkage))
            pass_counts = "/".join(str(count) for count in passes)
            case_scores = "  ".join(f"{value:.3f}" for value in scores)
            print(f"{slope_shrinkage:9g}  {ridge:5g}  {pass_counts:>26}   "
                  f"{average:.3f}   {case_scores}", flush=True)

    _, _, _, chosen_ridge, chosen_slope_shrinkage = max(results)
    weights = fit(training_rows(cases, chosen_slope_shrinkage), chosen_ridge)
    print(f"Selected ridge: {chosen_ridge:g}")
    print(f"SLOPE_SHRINKAGE = {chosen_slope_shrinkage!r}")
    print("WEIGHTS = (" + ", ".join(f"{weight:.10f}" for weight in weights) + ")")


if __name__ == "__main__":
    main()
