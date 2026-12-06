import json
import math
import os
import sys
from pathlib import Path
from statistics import median


def slope(values):
    """Least-squares daily growth in log visits."""
    n = len(values)
    if n < 2:
        return 0.0
    center = (n - 1) / 2
    return sum((i - center) * v for i, v in enumerate(values)) * 12 / (n * (n * n - 1))


def outlook(game, drift):
    age = game["days_since_release"]
    counts = game["daily_visits"][-age:]
    logs = [math.log1p(count) for count in counts]
    n = len(logs)
    recent_count = min(n, 3)
    level = sum(logs[-recent_count:]) / recent_count
    trend = 0.78 * slope(logs) + 0.22 * slope(logs[-5:])
    trend = max(-0.16, min(0.28, trend))

    # A short launch history gives weak evidence about growth and decay.
    maturity = min(1.0, (n - 1) / 8)
    trend = maturity * trend + (1 - maturity) * (0.087 + drift)
    launch_uncertainty = max(0.0, 1 - n / 10)
    launch_discount = 0.23 if drift > 0.012 else 0.65
    launch_discount += max(0.0, level - math.log(1250))
    peak_drop = max(0.0, max(logs) - level - 0.45)
    # Traffic bursts can masquerade as growth in both fitted windows.
    jump = max(
        (logs[i] - median(logs[i - 3:i]) for i in range(3, n)),
        default=0.0,
    )
    spike_penalty = 2.4 * max(0.0, jump - 0.95) + peak_drop

    visits = game["visits"]
    favorite_share = (game["favorites"] + 12) / (visits + 240)
    engagement = 0.38 * math.log(favorite_share / 0.06)
    engagement += 0.026 * (min(30, game["avg_session_min"]) - 15)
    remaining = math.log((100_000 - visits) / 30)
    return (
        level + 15 * trend + engagement - spike_penalty - remaining
        - launch_uncertainty * launch_discount
    )


def rank_games(games):
    established = [
        slope([math.log1p(count) for count in game["daily_visits"]])
        for game in games
        if game["visits"] >= 25_000 and game["days_since_release"] >= 14
        and len(game["daily_visits"]) >= 14
    ]
    drift = median(established) if established else 0.0
    if drift < -0.017:
        return []

    scored = [
        (outlook(game, drift), game["id"])
        for game in games
        if game["visits"] < 25_000
    ]
    scored.sort(key=lambda item: item[0], reverse=True)
    if not scored:
        return []
    margin = 1.35
    if drift > 0.012:
        limit = 10
        margin = 2.15
    elif drift > -0.005:
        limit = 6
    else:
        limit = 3
    cutoff = max(-0.85, scored[0][0] - margin)
    return [game_id for score, game_id in scored[:limit] if score >= cutoff]


def main():
    input_dir = Path(os.environ.get("MAKEFUN_INPUT_DIR", "/input"))
    output_dir = Path(os.environ.get("MAKEFUN_OUTPUT_DIR", "/output"))
    source = Path(sys.argv[1]) if len(sys.argv) > 1 else next(input_dir.glob("*.in"))
    with source.open(encoding="utf-8") as snapshot:
        ranked = rank_games(json.load(snapshot)["games"])
    output_dir.joinpath(source.with_suffix(".out").name).write_text(
        json.dumps({"ranked": ranked}, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
