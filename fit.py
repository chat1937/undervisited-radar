"""Refit main.py's weights with `python fit.py /path/to/kit/examples`."""

import argparse
import json
from pathlib import Path

from main import ELIGIBLE_LIMIT, features, sigmoid, week_drift


# L2 penalties in the same order as main.WEIGHTS.
PENALTIES = (0.05, 1.0, 1.0, 0.5, 1.0, 1.0, 1.0, 1.0, 0.3, 0.15, 2.0)


def training_rows(examples):
    for source in sorted((examples / "input").glob("*.in")):
        reference = examples / "reference" / source.with_suffix(".out").name
        truth = json.loads(reference.read_text(encoding="utf-8")).get("breakouts")
        if truth is None:
            continue
        breakouts = set(truth)
        games = json.loads(source.read_text(encoding="utf-8"))["games"]
        drift = week_drift(games)
        for game in games:
            if game["visits"] < ELIGIBLE_LIMIT:
                yield features(game, drift), game["id"] in breakouts


def solve(matrix, rhs):
    """Solve the positive definite Newton system by elimination."""
    size = len(rhs)
    for col in range(size):
        diagonal = matrix[col][col]
        for row in range(col + 1, size):
            factor = matrix[row][col] / diagonal
            for j in range(col + 1, size):
                matrix[row][j] -= factor * matrix[col][j]
            rhs[row] -= factor * rhs[col]

    solution = [0.0] * size
    for i in reversed(range(size)):
        tail = sum(matrix[i][j] * solution[j] for j in range(i + 1, size))
        solution[i] = (rhs[i] - tail) / matrix[i][i]
    return solution


def fit(rows):
    size = len(PENALTIES)
    weights = [-4.0] + [0.0] * (size - 1)
    for _ in range(20):
        gradient = [penalty * w for penalty, w in zip(PENALTIES, weights)]
        hessian = [[0.0] * size for _ in PENALTIES]
        for x, y in rows:
            p = sigmoid(sum(w * value for w, value in zip(weights, x)))
            for i, value in enumerate(x):
                gradient[i] += (p - y) * value
                scale = p * (1 - p) * value
                for j in range(i + 1):
                    hessian[i][j] += scale * x[j]
        for i, penalty in enumerate(PENALTIES):
            hessian[i][i] += penalty
            for j in range(i):
                hessian[j][i] = hessian[i][j]

        step = solve(hessian, gradient)
        largest = max(map(abs, step))
        damping = 2.0 / max(2.0, largest)
        weights = [w - damping * delta for w, delta in zip(weights, step)]
        if largest < 1e-7:
            break
    return weights


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("examples", type=Path)
    rows = list(training_rows(parser.parse_args().examples))
    print("WEIGHTS = (")
    for weight in fit(rows):
        print(f"    {weight:.10f},")
    print(")")
