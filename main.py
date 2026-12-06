"""Rank eligible games by their chance of reaching 100,000 visits."""

import json
import math
import os
from pathlib import Path
from statistics import median


ELIGIBLE_LIMIT = 25_000
BREAKOUT_TOTAL = 100_000
SLOPE_SHRINKAGE = 30.0


def slope(values):
    size = len(values)
    if size < 2:
        return 0.0
    center = (size - 1) / 2
    covariance = sum((day - center) * value for day, value in enumerate(values))
    return 12 * covariance / (size * (size * size - 1))


def aggregate_drift(games):
    totals = [sum(day) for day in zip(*(game["daily_visits"] for game in games))]
    return slope([math.log1p(total) for total in totals])


def platform_drift(games):
    established = [game for game in games if game["visits"] >= ELIGIBLE_LIMIT]
    if len(established) < 5:
        return 0.0
    all_drift = aggregate_drift(games)
    established_drift = aggregate_drift(established)
    typical_drift = median(
        slope([math.log1p(visits) for visits in game["daily_visits"]])
        for game in established
    )
    # Cap the influence of large games and recent launches on the week estimate.
    aggregate_adjustment = (all_drift + established_drift) / 2 - typical_drift
    return typical_drift + 0.1 * max(-0.02, min(0.02, aggregate_adjustment))


def game_features(game, drift, *, slope_shrinkage=SLOPE_SHRINKAGE):
    age = game["days_since_release"]
    history = game["daily_visits"][-age:]
    days = len(history)
    recent = history[-3:]
    level = sum(recent) / len(recent)
    log_history = [math.log1p(visits) for visits in history]
    trend = slope(log_history)
    center = (days - 1) / 2
    mean_log = sum(log_history) / days
    residual = math.sqrt(sum(
        (value - mean_log - (day - center) * trend) ** 2
        for day, value in enumerate(log_history)
    ) / days)

    # Shrink slopes with little history, and discount spike-driven growth.
    time_variance = days * (days * days - 1) / 12
    if days >= 5:
        # A small residual across several days gives the slope more support.
        noise_ratio = max(0.10, residual) / 0.14
        slope_shrinkage *= min(1.0, noise_ratio ** 2)
    growth = 10 * trend * time_variance / (time_variance + slope_shrinkage)
    growth *= math.exp(-9 * max(0, residual - 0.22))

    total = game["visits"]
    level_to_gap = math.log((level + 10) * 30 / (BREAKOUT_TOTAL - total)) + 2
    favorite_share = 10 * (game["favorites"] + 4) / (total + 80) - 0.6
    session_length = (game["avg_session_min"] - 15) / 10
    return (
        1.0,
        level_to_gap,
        growth,
        min(favorite_share, 0.34),
        min(session_length, 1.0),
        math.log((max(history) + 10) / (level + 10)),
        40 * drift,
        math.log1p(age) / 4,
        max(0, growth) * min(1.5, max(0, level_to_gap)),
    )


def probability(features, weights):
    logit = sum(value * weight for value, weight in zip(features, weights))
    return 1 / (1 + math.exp(-max(-40, min(40, logit))))


# Intercept, recent level, sustained growth, favorites share, session length,
# spike size, platform drift, age, and the interaction of level with growth.
WEIGHTS = (
    -3.2020917896, 0.8653048036, 1.2468884258, 0.8230932607, 0.8075786712,
    -0.8762147978, 0.9477604804, -0.8088319865, 1.0024205444,
)
PICK_LIMIT = 10
MIN_CREDIBLE_PROBABILITY = 0.12
NO_BREAKOUT_DRIFT = -0.017
DISCOUNTS = tuple(1 / math.log2(rank + 2) for rank in range(PICK_LIMIT))
IDEAL_GAINS = (0.0,) + tuple(
    sum(DISCOUNTS[:length]) for length in range(1, PICK_LIMIT + 1)
)


def other_breakout_counts(probabilities, excluded):
    """Distribution of the number of other breakouts, with the last bin a tail."""
    counts = [1.0] + [0.0] * (PICK_LIMIT - 1)
    for index, chance in enumerate(probabilities):
        if index == excluded:
            continue
        counts[-1] += chance * counts[-2]
        for count in range(PICK_LIMIT - 2, 0, -1):
            counts[count] = counts[count] * (1 - chance) + counts[count - 1] * chance
        counts[0] *= 1 - chance
    return counts


def best_prefix(probabilities, minimum_breakouts):
    # Each pick contributes only when it breaks out. Condition on that event
    # when averaging the inverse denominator over the other games' outcomes.
    limit = min(len(probabilities), PICK_LIMIT)
    length_gains = [0.0] * (limit + 1)
    if minimum_breakouts == 0:
        length_gains[0] = math.prod(1 - chance for chance in probabilities)
    for index in range(limit):
        counts = other_breakout_counts(probabilities, index)
        gain = DISCOUNTS[index] * probabilities[index]
        for length in range(index + 1, limit + 1):
            inverse_ideal = sum(
                mass / IDEAL_GAINS[max(length, other_count + 1)]
                for other_count, mass in enumerate(counts)
                if other_count + 1 >= minimum_breakouts
            )
            length_gains[length] += gain * inverse_ideal
    return max(range(limit + 1), key=length_gains.__getitem__)


def rank_games(games, weights=WEIGHTS, *, slope_shrinkage=SLOPE_SHRINKAGE):
    games = list({game["id"]: game for game in games}.values())
    drift = platform_drift(games)
    candidates = sorted(
        (
            (
                probability(game_features(game, drift, slope_shrinkage=slope_shrinkage), weights),
                game["id"],
            )
            for game in games
            if game["visits"] < ELIGIBLE_LIMIT
        ),
        key=lambda candidate: (-candidate[0], candidate[1]),
    )
    if not candidates or drift < NO_BREAKOUT_DRIFT:
        return []
    if candidates[0][0] < MIN_CREDIBLE_PROBABILITY:
        return []

    # Condition on the known lower bounds for quiet, normal, and viral weeks
    # when the snapshot has enough established games to estimate the drift.
    if len(games) - len(candidates) < 5:
        minimum_breakouts = 0
    elif drift < -0.001:
        minimum_breakouts = 2
    elif drift < 0.014:
        minimum_breakouts = 4
    else:
        minimum_breakouts = PICK_LIMIT
    minimum_breakouts = min(minimum_breakouts, len(candidates))
    length = best_prefix([chance for chance, _ in candidates], minimum_breakouts)
    return [game_id for _, game_id in candidates[:length]]


def main():
    input_dir = Path(os.environ.get("INPUT_DIR", "/input"))
    output_dir = Path(os.environ.get("OUTPUT_DIR", "/output"))
    (input_path,) = input_dir.glob("*.in")
    snapshot = json.loads(input_path.read_text(encoding="utf-8"))
    ranked = rank_games(snapshot["games"])
    output_dir.mkdir(parents=True, exist_ok=True)
    answer = json.dumps({"ranked": ranked}, separators=(",", ":"))
    (output_dir / input_path.with_suffix(".out").name).write_text(
        answer + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
