import json
import math
import statistics
import sys
from pathlib import Path


WEIGHTS = (0.40, 0.08, 0.30, 0.07, 0.01, 0.05, 0.03, 0.06)


def active_visits(game):
    daily = game.get("daily_visits", [])
    age = max(1, int(game.get("days_since_release", 1)))
    return daily[-min(len(daily), age, 14):]


def log_slope(values):
    if len(values) < 2:
        return 0.0
    logged = [math.log1p(max(0, value)) for value in values]
    center = (len(logged) - 1) / 2
    denominator = sum((index - center) ** 2 for index in range(len(logged)))
    return sum(
        (index - center) * value for index, value in enumerate(logged)
    ) / denominator


def features(game):
    daily = active_visits(game)
    if not daily:
        daily = [0]

    recent = daily[-7:]
    prior_length = min(7, max(1, len(daily) // 2))
    prior = daily[:-prior_length]
    baseline = statistics.median(prior) if prior else statistics.median(daily)
    recent_average = statistics.fmean(daily[-3:])

    breadth = sum(value > 1.2 * (baseline + 1) for value in recent) / len(recent)
    rising_window = daily[-8:]
    rising_pairs = sum(
        later > earlier for earlier, later in zip(rising_window, rising_window[1:])
    )
    rising_share = rising_pairs / max(1, len(rising_window) - 1)

    visits = max(0, int(game.get("visits", 0)))
    favorites = max(0, int(game.get("favorites", 0)))
    session = max(0.1, float(game.get("avg_session_min", 0.1)))
    age = max(1, int(game.get("days_since_release", 1)))

    return (
        math.log1p(recent_average),
        math.log((statistics.median(recent) + 1) / (baseline + 1)),
        breadth,
        rising_share,
        log_slope(daily[-7:]),
        math.log((favorites + 1) / (visits + 1)),
        math.log(session),
        -math.log1p(age),
    )


def platform_drift(games):
    established = [
        game for game in games
        if int(game.get("visits", 0)) >= 25000
        and int(game.get("days_since_release", 1)) >= 14
    ]
    if len(established) < 8:
        return None
    return statistics.median(
        log_slope(active_visits(game)[-7:]) for game in established
    )


def shortlist_size(drift, eligible_count):
    if drift is None:
        return min(10, eligible_count)
    if drift < -0.018:
        return 0
    if drift < 0.005:
        return min(3, eligible_count)
    if drift < 0.015:
        return min(8, eligible_count)
    return min(10, eligible_count)


def ranked_games(games):
    eligible = [game for game in games if int(game.get("visits", 0)) < 25000]
    if not eligible:
        return []

    rows = [features(game) for game in eligible]
    columns = list(zip(*rows))
    means = [statistics.fmean(column) for column in columns]
    deviations = [statistics.pstdev(column) for column in columns]

    scores = []
    for row in rows:
        score = 0.0
        for weight, value, average, deviation in zip(
            WEIGHTS, row, means, deviations
        ):
            if deviation > 1e-9:
                z_score = max(-3.0, min(3.0, (value - average) / deviation))
                score += weight * z_score
        scores.append(score)

    drift = platform_drift(games)
    count = shortlist_size(drift, len(eligible))
    order = sorted(range(len(eligible)), key=lambda index: scores[index], reverse=True)
    ranked = [eligible[index]["id"] for index in order[:count]]
    eligible_ids = {game["id"] for game in eligible}
    validated = []
    seen = set()
    for game_id in ranked:
        if game_id in eligible_ids and game_id not in seen:
            validated.append(game_id)
            seen.add(game_id)
        if len(validated) == 10:
            break
    return validated


def main():
    if len(sys.argv) > 1:
        input_path = Path(sys.argv[1])
    else:
        input_files = sorted(Path("/input").glob("*.in"))
        if not input_files:
            raise FileNotFoundError("No input snapshot found in /input")
        input_path = input_files[0]

    if len(sys.argv) > 2:
        output_path = Path(sys.argv[2])
    else:
        output_path = Path("/output") / f"{input_path.stem}.out"

    snapshot = json.loads(input_path.read_text(encoding="utf-8"))
    answer = {"ranked": ranked_games(snapshot.get("games", []))}
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(answer, separators=(",", ":")), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
