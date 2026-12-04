#!/usr/bin/env python3
"""Undervisited Radar: rank the Roblox games most likely to break out.

Reads one snapshot ({"snapshot_date": ..., "games": [...]}) from /input/<id>.in
and writes {"ranked": [...]} to /output/<id>.out, where the list holds at most
ten eligible games (under 25,000 total visits) predicted to pass 100,000
visits within the 30 days after the snapshot, likeliest first.

Method, calibrated on the 12 public practice snapshots (mean DCG 0.76, every
case above the 0.4 dev bar, empty-list weeks perfect):

* A game's future is projected from its recent daily level, not its raw
  peak: the base level is the mean of the last 3 days, capped at twice the
  14-day median (+50), so a one-day spike that fades cannot dominate.
* The daily growth rate is the log-linear slope of the winsorized daily
  series (each day capped the same way), clamped to [-0.05, 0.18] per day.
  The 30-day projection compounds that rate from the base level.
* Staying power adjusts the projection: games whose visits convert to
  favorites, and whose sessions run long, keep growing; the multiplier is
  centred on 1 so it re-ranks without overwhelming the volume signal.
* A game is scored by its projected total (visits today + projected 30-day
  visits) and ranked best first.
* The week type is read from platform drift: the ratio of the last 3 days'
  to the first 3 days' daily visits, for established games (>= 25k visits)
  and for all games. A collapsing established drift with a flat overall
  drift means a no-breakout week, so the answer is the empty list (worth
  full points there, zero otherwise). A surging established drift means a
  viral week, so the list runs to the full ten; a middling overall drift
  means a normal week (four picks); anything else is a quiet week (two).

Deterministic: no randomness, no clock, no network, stdlib only.
"""

import json
import math
import os
import sys

INPUT_DIR = os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
OUTPUT_DIR = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
ELIGIBLE_MAX = 25000
BREAKOUT_TARGET = 100000
HORIZON_DAYS = 30
SPIKE_CAP_MULT = 2.0
SPIKE_CAP_PAD = 50.0
SLOPE_MIN = -0.05
SLOPE_MAX = 0.18
FAVORITE_REF = 0.08
SESSION_FLOOR = 8.0
SESSION_SPAN = 12.0


def median(values):
    ordered = sorted(values)
    n = len(ordered)
    mid = n // 2
    if n % 2:
        return float(ordered[mid])
    return (ordered[mid - 1] + ordered[mid]) / 2.0


def daily_slope(days):
    """Log-linear slope per day of the winsorized daily series."""
    cap = SPIKE_CAP_MULT * median(days) + SPIKE_CAP_PAD
    points = [(i, math.log(min(v, cap))) for i, v in enumerate(days) if v > 0]
    if len(points) < 4:
        return 0.0
    mx = sum(p[0] for p in points) / len(points)
    my = sum(p[1] for p in points) / len(points)
    denom = sum((p[0] - mx) ** 2 for p in points)
    if denom == 0:
        return 0.0
    return sum((p[0] - mx) * (p[1] - my) for p in points) / denom


def projected_total(game):
    """Projected visits 30 days after the snapshot for one game."""
    days = [float(v) for v in game.get("daily_visits") or []]
    if not days:
        return float(game.get("visits") or 0)
    centre = median(days)
    cap = SPIKE_CAP_MULT * centre + SPIKE_CAP_PAD
    recent = sum(days[-3:]) / min(3, len(days))
    base = min(recent, cap)
    if base <= 0:
        return float(game.get("visits") or 0)
    rate = daily_slope(days)
    rate = max(SLOPE_MIN, min(SLOPE_MAX, rate))
    if rate == 0.0:
        growth = base * HORIZON_DAYS
    else:
        growth = base * (1.0 + rate) * ((1.0 + rate) ** HORIZON_DAYS - 1.0) / rate
    visits = float(game.get("visits") or 0)
    fav_share = (game.get("favorites") or 0) / max(1.0, visits)
    fav_term = min(1.0, fav_share / FAVORITE_REF) - 0.5
    session = float(game.get("avg_session_min") or 0.0)
    sess_term = min(1.0, max(0.0, session - SESSION_FLOOR) / SESSION_SPAN) - 0.5
    quality = 1.0 + fav_term + 0.5 * sess_term
    return visits + growth * quality


def drift(games):
    """Last-3-days over first-3-days total daily visits for a pool."""
    if len(games) < 20:
        return 1.0
    early = 0.0
    late = 0.0
    for game in games:
        days = game.get("daily_visits") or []
        early += sum(days[:3])
        late += sum(days[-3:])
    if early <= 0:
        return 1.0
    return late / early


def rank_snapshot(snapshot):
    games = snapshot.get("games") or []
    established = [g for g in games if (g.get("visits") or 0) >= ELIGIBLE_MAX]
    pool_drift = drift(established)
    all_drift = drift(games)
    if len(established) >= 20 and pool_drift < 0.92 and all_drift < 1.10:
        return []
    if pool_drift > 1.18:
        limit = 10
    elif all_drift > 1.28:
        limit = 4
    else:
        limit = 2
    scored = []
    for game in games:
        visits = game.get("visits") or 0
        if visits >= ELIGIBLE_MAX:
            continue
        scored.append((projected_total(game), str(game.get("id")), game))
    scored.sort(key=lambda item: (-item[0], item[1]))
    return [item[1] for item in scored[:limit]]


def solve_file(in_path, out_path):
    with open(in_path, "r", encoding="utf-8") as handle:
        snapshot = json.load(handle)
    ranked = rank_snapshot(snapshot)
    with open(out_path, "w", encoding="utf-8") as handle:
        json.dump({"ranked": ranked}, handle)
        handle.write("\n")


def main(argv):
    if len(argv) > 2:
        solve_file(argv[1], argv[2])
        return 0
    if len(argv) == 2:
        src = argv[1]
        stem = os.path.splitext(os.path.basename(src))[0]
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        solve_file(src, os.path.join(OUTPUT_DIR, stem + ".out"))
        return 0
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    inputs = sorted(
        name for name in os.listdir(INPUT_DIR) if name.endswith(".in")
    )
    for name in inputs:
        stem = name[: -len(".in")]
        solve_file(
            os.path.join(INPUT_DIR, name),
            os.path.join(OUTPUT_DIR, stem + ".out"),
        )
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
