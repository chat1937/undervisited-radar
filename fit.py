"""Select ridge strength by snapshot and refit with `python fit.py /path/to/kit/examples`."""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from statistics import fmean

from main import (
    DISCOUNTS,
    ELIGIBLE_LIMIT,
    IDEAL,
    MAX_PICKS,
    features,
    rank_candidates,
    sigmoid,
    week_drift,
)


# L2 penalties in the same order as main.WEIGHTS.
PENALTIES = (0.05, 1.0, 1.0, 0.5, 1.0, 1.0, 1.0, 1.0, 0.3, 0.15, 2.0)
STRENGTHS = (0.125, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0)
BARS = (0.2, 0.4, 0.6)


@dataclass
class Snapshot:
    name: str
    breakouts: set[str]
    candidates: list[tuple[str, tuple[float, ...]]]

    @property
    def breakout_group(self):
        count = len(self.breakouts)
        if count == 0:
            return "0"
        if count < 4:
            return "1-3"
        if count <= MAX_PICKS:
            return "4-10"
        return "11+"

    def training_rows(self):
        return [(x, game_id in self.breakouts) for game_id, x in self.candidates]


def read_snapshots(examples):
    for source in sorted((examples / "input").glob("*.in")):
        reference = examples / "reference" / source.with_suffix(".out").name
        truth = json.loads(reference.read_text(encoding="utf-8")).get("breakouts")
        if truth is None:
            continue
        games = json.loads(source.read_text(encoding="utf-8"))["games"]
        drift = week_drift(games)
        candidates = [
            (game["id"], features(game, drift))
            for game in games
            if game["visits"] < ELIGIBLE_LIMIT
        ]
        yield Snapshot(source.stem, set(truth), candidates)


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


def fit(rows, strength):
    size = len(PENALTIES)
    penalties = [strength * penalty for penalty in PENALTIES]
    weights = [-4.0] + [0.0] * (size - 1)
    for _ in range(20):
        gradient = [penalty * w for penalty, w in zip(penalties, weights)]
        hessian = [[0.0] * size for _ in PENALTIES]
        for x, y in rows:
            p = sigmoid(sum(w * value for w, value in zip(weights, x)))
            for i, value in enumerate(x):
                gradient[i] += (p - y) * value
                scale = p * (1 - p) * value
                for j in range(i + 1):
                    hessian[i][j] += scale * x[j]
        for i, penalty in enumerate(penalties):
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


def held_out_predictions(snapshots, strength):
    rows_by_snapshot = [snapshot.training_rows() for snapshot in snapshots]
    for index, snapshot in enumerate(snapshots):
        training = [row for i, rows in enumerate(rows_by_snapshot) if i != index for row in rows]
        yield snapshot, rank_candidates(snapshot.candidates, fit(training, strength))


def dcg(picks, breakouts):
    if not breakouts:
        return float(not picks)
    gain = sum(discount for game_id, discount in zip(picks, DISCOUNTS) if game_id in breakouts)
    return gain / IDEAL[max(len(picks), min(len(breakouts), MAX_PICKS))]


def validate(snapshots, strength):
    scores = {group: [] for group in ("1-3", "4-10", "11+", "0")}
    passes = {group: [] for group in scores}
    for snapshot, picks in held_out_predictions(snapshots, strength):
        score = dcg(picks, snapshot.breakouts)
        bars = BARS if snapshot.breakouts else (1.0,)
        scores[snapshot.breakout_group].append(score)
        passes[snapshot.breakout_group].append(fmean(score >= bar - 1e-9 for bar in bars))
    group_scores = [fmean(values) if values else None for values in scores.values()]
    mean_pass_rate = fmean(fmean(values) for values in passes.values() if values)
    return group_scores, mean_pass_rate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("examples", type=Path)
    snapshots = list(read_snapshots(parser.parse_args().examples))
    if len(snapshots) < 2:
        parser.error("at least two labeled snapshots are needed for validation")
    print("Held-out DCG by breakout count")
    print("Ridge     1-3    4-10     11+       0  Mean DCG  Bar pass")
    results = []
    for strength in STRENGTHS:
        scores, pass_rate = validate(snapshots, strength)
        mean_score = fmean(score for score in scores if score is not None)
        results.append((pass_rate, mean_score, strength))
        group_scores = "  ".join(f"{score:6.3f}" if score is not None else "     -" for score in scores)
        print(f"{strength:5g}  {group_scores}     {mean_score:.3f}     {pass_rate:.3f}")
    # Compare competition bars first, then continuous DCG, then stronger shrinkage.
    _, _, strength = max(results)
    rows = [row for snapshot in snapshots for row in snapshot.training_rows()]
    print(f"Selected ridge strength {strength:g}. Refitting on {len(snapshots)} snapshots.")
    print("WEIGHTS = (")
    for weight in fit(rows, strength):
        print(f"    {weight:.10f},")
    print(")")


if __name__ == "__main__":
    main()
