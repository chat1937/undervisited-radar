import json
import math
import os
from pathlib import Path
from statistics import fmean, median


ELIGIBLE_LIMIT = 25_000
BREAKOUT_TOTAL = 100_000
MAX_PICKS = 10
DISCOUNTS = tuple(1 / math.log2(rank + 2) for rank in range(MAX_PICKS))
IDEAL = tuple(sum(DISCOUNTS[:length]) for length in range(MAX_PICKS + 1))

# Ridge logistic regression on the 12 practice snapshots. See fit.py.
WEIGHTS = (
    -2.9081325306,  # Intercept
    1.5741621801,  # Recent traffic relative to the breakout gap
    1.4027746896,  # Sustained log growth
    -2.6718026506,  # Spike or fade
    0.9040659325,  # Launch age
    -1.3096095839,  # High traffic at launch
    1.0249441687,  # Favorites share
    1.0481097332,  # Session length
    0.4336961505,  # Platform drift
    -2.5701407363,  # Evidence of a no-breakout week
    0.0884424211,  # Growth in the most recent days
)


def log_slope(log_counts):
    size = len(log_counts)
    if size < 2:
        return 0.0
    center = (size - 1) / 2
    return 12 * sum((i - center) * y for i, y in enumerate(log_counts)) / (
        size * (size * size - 1)
    )


def aggregate_drift(histories):
    totals = (sum(column) for column in zip(*histories))
    return log_slope([math.log1p(total) for total in totals])


def week_drift(games):
    all_histories = [game["daily_visits"] for game in games]
    established = [
        game["daily_visits"] for game in games if game["visits"] >= ELIGIBLE_LIMIT
    ]
    histories = established or all_histories
    typical = median(log_slope(list(map(math.log1p, days))) for days in histories)
    if not established:
        return typical
    # Aggregate traffic is noisier and tends to rise as launches add visits.
    # Center its two signals on typical flat-week values and limit their influence.
    aggregate = (
        (aggregate_drift(all_histories) - 0.026)
        + (aggregate_drift(established) - 0.012)
    ) / 2
    return typical + 0.15 * max(-0.012, min(0.012, aggregate - typical))


def features(game, drift):
    visits = game["visits"]
    age = game["days_since_release"]
    # Ignore days before release. A small offset stabilizes the logs at low counts.
    logs = [math.log(day + 10) for day in game["daily_visits"][-age:]]
    active_days = len(logs)
    recent = fmean(logs[-3:])
    gap = BREAKOUT_TOTAL - visits
    level = math.log(30 * (math.exp(recent) + 10) / gap) + 1.5

    slope = log_slope(logs)
    sustained = max(0.0, min(0.18, slope) - 0.035) / 0.07
    sustained *= min(1.0, (active_days - 1) / 7)
    if active_days >= 7:
        late_growth = (recent - fmean(logs[-7:-4])) / 0.4
    else:
        late_growth = max(-0.1, min(0.2, slope)) * min(1.0, (active_days - 1) / 5) / 0.08

    jump = max((later - earlier for earlier, later in zip(logs, logs[1:])), default=0.0)
    spike = max(0.0, jump - 0.7) + max(0.0, max(logs) - recent - 0.35)
    launch = max(0.0, 1 - (age - 1) / 7)
    launch_traffic = 0.0
    if age <= 14:
        launch_traffic = 3 * max(0.0, fmean(logs[:3]) - math.log(1100))

    favorites = math.log((game["favorites"] + 5) / (visits + 100)) - math.log(0.06)
    session = math.log((min(game["avg_session_min"], 25) + 3) / 18)
    weak_week = max(0.0, min(1.0, (-drift - 0.014) / 0.004))
    return (
        1.0, level, sustained, spike, launch, launch_traffic, favorites, session,
        drift / 0.012, weak_week, late_growth,
    )


def sigmoid(log_odds):
    return 1 / (1 + math.exp(-max(-40.0, min(40.0, log_odds))))


def best_prefix(probabilities):
    limit = min(MAX_PICKS, len(probabilities))
    expected = [math.prod(1 - p for p in probabilities)] + [0.0] * limit
    for rank, p in enumerate(probabilities[:limit]):
        # Given a hit at this rank, count other hits under independent Bernoulli
        # probabilities. Bucket nine includes all larger counts.
        counts = [1.0] + [0.0] * (MAX_PICKS - 1)
        for index, other in enumerate(probabilities):
            if index == rank:
                continue
            counts[-1] += other * counts[-2]
            for k in range(MAX_PICKS - 2, 0, -1):
                counts[k] = (1 - other) * counts[k] + other * counts[k - 1]
            counts[0] *= 1 - other

        for length in range(rank + 1, limit + 1):
            inverse_ideal = sum(
                mass / IDEAL[max(length, other_hits + 1)]
                for other_hits, mass in enumerate(counts)
            )
            expected[length] += DISCOUNTS[rank] * p * inverse_ideal
    return max(range(limit + 1), key=expected.__getitem__)


def predict(games):
    by_id = {game["id"]: game for game in games}
    eligible = [game for game in by_id.values() if game["visits"] < ELIGIBLE_LIMIT]
    if not eligible:
        return []
    drift = week_drift(by_id.values())
    scored = []
    for game in eligible:
        log_odds = sum(w * x for w, x in zip(WEIGHTS, features(game, drift)))
        scored.append((sigmoid(log_odds), game["id"]))
    scored.sort(key=lambda row: row[0], reverse=True)
    length = best_prefix([p for p, _ in scored])
    return [game_id for _, game_id in scored[:length]]


def main():
    input_dir = Path(os.environ.get("INPUT_DIR", "/input"))
    output_dir = Path(os.environ.get("OUTPUT_DIR", "/output"))
    (source,) = input_dir.glob("*.in")
    snapshot = json.loads(source.read_text(encoding="utf-8"))
    result = {"ranked": predict(snapshot["games"])}
    output_dir.mkdir(parents=True, exist_ok=True)
    output = output_dir / source.with_suffix(".out").name
    output.write_text(json.dumps(result) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
