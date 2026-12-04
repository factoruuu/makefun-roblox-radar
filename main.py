#!/usr/bin/env python3
"""Undervisited Radar: rank the Roblox games most likely to break out.

Reads one snapshot of game records ({"snapshot_date": ..., "games": [...]})
and writes {"ranked": [...]}: the eligible games (total visits under
25,000) most likely to reach 100,000 visits within 30 days, likeliest
first, at most 10 of them, possibly none.

Method
------
Each eligible game is scored by an ensemble of two logistic
regressions fitted offline on the 12 public practice snapshots
(2,325 eligible games, 68 breakouts):

* Model A uses projection/growth features only: two 30-day
  projections of the game's total visits -- one from a log-linear fit
  over the whole daily series, one restricted to the active window
  (leading pre-release zeros ignored) -- expressed as
  log10(projected total / 100,000); the fitted growth slopes (whole
  series, active window, last 7 days) and the acceleration (last-7
  slope minus first-7 slope); the current daily level (mean and
  median of the last days); and a snapshot-level "drift": whether the
  established games' daily visits are rising or falling
  platform-wide, which separates viral weeks from quiet ones.
* Model B adds the spike guard and snapshot context: how much of the
  recent week sits in its single biggest day, whether the last day is
  the peak and how long ago the peak was, the series' noisiness, the
  growth of the level across the window, and the game's staying-power
  signals (favorites per visit, average session length), size and age.

The final probability is the 50/50 average of the two models, shrunk
toward zero by a factor of 0.8 (the fit is somewhat overconfident;
the shrink was validated by leave-one-snapshot-out evaluation).

The output length is adaptive: games are ranked by breakout
probability, and the prefix length k (0..10) that maximises the exact
expected competition score is chosen. The expectation is computed with
the Poisson-binomial distribution of the total breakout count (from
all eligible games' probabilities) combined with the exact joint
distribution of hits and DCG-style rank weights over the picked
prefix. In a week where nothing is likely to break out this returns
an empty list, which is the only way to score on such a week.

Deterministic, standard library only, far under the 2-second cap.
"""

import json
import math
import os
import statistics
import sys

ELIGIBLE_MAX_VISITS = 25000
BREAKOUT_VISITS = 100000
MAX_PICKS = 10

# Rank weights of the scoring rule: a correct pick at rank i (1-based)
# earns 1 / log2(i + 1); RANK_SUM[m] is the normaliser for m ranks.
RANK_W = [1.0 / math.log2(i + 1) for i in range(1, MAX_PICKS + 1)]
RANK_SUM = [0.0]
for _w in RANK_W:
    RANK_SUM.append(RANK_SUM[-1] + _w)

# Probabilities are shrunk toward zero by this factor before the
# list-length choice: the fitted model is somewhat overconfident,
# and the shrink (validated by leave-one-snapshot-out on the practice
# snapshots) keeps quiet weeks from drawing picks they cannot pay for.
SHRINK = 0.8

# Model A: logistic regression on projection/growth features.
# Each entry: (feature name, weight, train mean, train std).
MODEL_A = [
    ("proj",      0.0940, -0.2479, 1.3785),
    ("proj_act",  0.4231, -0.7762, 0.8945),
    ("slope",    -0.2409,  0.1235, 0.2043),
    ("slope_act", 0.4229,  0.0196, 0.1025),
    ("slope_r7",  0.3705,  0.1791, 0.4147),
    ("accel",    -0.2157,  0.0897, 0.5376),
    ("lvl",       0.6749,  2.0465, 0.6715),
    ("lvl_med",   0.2551,  1.7739, 0.8368),
    ("drift",     0.6807,  0.0739, 0.1957),
]
MODEL_A_BIAS = -4.8026

# Model B: Model A's features plus the spike guard (spike share of the
# biggest recent day, last-day vs median, peak position and age, series
# noisiness) and snapshot context (level growth across the window,
# favorites ratio, session length, size, age, active share, and the
# slope x staying-power interactions).
MODEL_B = [
    ("proj",         0.1972, -0.2479, 1.3785),
    ("proj_act",     0.9224, -0.7762, 0.8945),
    ("slope",       -0.7373,  0.1235, 0.2043),
    ("slope_act",    0.0438,  0.0196, 0.1025),
    ("slope_r7",    -0.0909,  0.1791, 0.4147),
    ("accel",       -0.0341,  0.0897, 0.5376),
    ("lvl",          0.5685,  2.0465, 0.6715),
    ("lvl_med",      0.4943,  1.7739, 0.8368),
    ("drift",        0.6193,  0.0739, 0.1957),
    ("gratio",       0.1331,  1.4755, 2.4219),
    ("spike",       -0.0406,  0.2685, 0.1694),
    ("last_log",     0.0463,  0.6431, 1.7944),
    ("peak_ratio",   0.8631,  0.6773, 0.2695),
    ("since_peak",  -0.2114,  0.7804, 0.6732),
    ("cv7",         -0.3697,  0.4646, 0.5200),
    ("fav",          0.4267,  0.0525, 0.0298),
    ("sess",         0.2474,  1.3899, 0.7748),
    ("logvis",       0.1144,  3.5005, 0.5711),
    ("age",         -0.7306,  1.5516, 0.6869),
    ("young",        0.1379,  0.1477, 0.2877),
    ("act",         -0.1379,  0.8523, 0.2877),
    ("slope_x_fav", -0.0288,  0.0651, 0.1316),
    ("slope_x_sess", 0.0113,  0.1667, 0.3325),
]
MODEL_B_BIAS = -5.7627


def ls_slope(y):
    """Least-squares slope and intercept of y over t = 0..len(y)-1."""
    n = len(y)
    if n == 0:
        return 0.0, 0.0
    if n == 1:
        return 0.0, float(y[0])
    tm = (n - 1) / 2.0
    ym = sum(y) / n
    num = 0.0
    den = 0.0
    for t, v in enumerate(y):
        num += (t - tm) * (v - ym)
        den += (t - tm) * (t - tm)
    slope = num / den if den > 0 else 0.0
    return slope, ym - slope * tm


def project(level, slope, days=30):
    """Projected visits over the next `days` days if the daily level
    keeps growing at the fitted log-slope (capped for sanity)."""
    s = min(0.30, max(-0.02, slope))
    if abs(s) < 1e-9:
        return min(level * days, 2e7)
    r = math.exp(s)
    return min(level * r * (r ** days - 1.0) / (r - 1.0), 2e7)


def snapshot_drift(games):
    """Platform drift: log ratio of the established games' daily
    visits in the last 3 days vs the first 3 days of the window."""
    est = [g for g in games if (g.get("visits") or 0) >= ELIGIBLE_MAX_VISITS]
    if not est:
        est = games
    recent = 0.0
    early = 0.0
    for g in est:
        dv = g.get("daily_visits") or []
        recent += sum(dv[-3:])
        early += sum(dv[:3])
    return math.log((recent + 1.0) / (early + 1.0))


def game_features(g, drift):
    """Features of one game: Model A's projection/growth inputs plus
    Model B's spike-guard and snapshot-context inputs."""
    dv = [float(x) for x in (g.get("daily_visits") or [0])]
    n = len(dv)
    visits = float(g.get("visits") or 0)
    logdv = [math.log1p(x) for x in dv]

    slope_all, icept = ls_slope(logdv)
    slope_r7, _ = ls_slope(logdv[-7:] if n >= 7 else logdv)
    slope_f7, _ = ls_slope(logdv[:7] if n >= 7 else logdv[: max(1, n // 2)])
    last3 = sum(dv[-3:]) / len(dv[-3:])
    level_fit = math.exp(icept + slope_all * (n - 1)) - 1.0
    level = max(last3, 0.35 * level_fit)
    proj30 = project(level, slope_all)

    # Active window: ignore the leading pre-release zeros, so a game
    # launched three days ago is judged on its three real days.
    nz = [i for i, x in enumerate(dv) if x > 0]
    if len(nz) >= 2:
        seg = logdv[nz[0]:]
        slope_act, icept_act = ls_slope(seg)
        tail = [dv[i] for i in nz[-3:]]
        lvl_act = sum(tail) / len(tail)
        lvl_act_fit = math.exp(icept_act + slope_act * (len(seg) - 1)) - 1.0
        lvl_act = max(lvl_act, 0.35 * lvl_act_fit)
        proj_act = project(lvl_act, slope_act)
    else:
        slope_act = slope_all
        proj_act = proj30

    recent = dv[-7:] if n >= 7 else dv
    med_recent = statistics.median(recent)
    sum_recent = sum(recent)
    mean_recent = sum_recent / len(recent)
    first3 = sum(dv[:3]) / len(dv[:3])
    peak = max(dv)
    peak_idx = dv.index(peak) if peak > 0 else n - 1

    favorites = float(g.get("favorites") or 0)
    fav_ratio = favorites / max(visits, 1.0)
    session = float(g.get("avg_session_min") or 0.0)
    days = max(1.0, float(g.get("days_since_release") or 1))

    return {
        # Model A: projection / growth.
        "proj": math.log10((visits + proj30) / BREAKOUT_VISITS),
        "proj_act": math.log10((visits + proj_act) / BREAKOUT_VISITS),
        "slope": slope_all,
        "slope_act": slope_act,
        "slope_r7": slope_r7,
        "accel": slope_r7 - slope_f7,
        "lvl": math.log10(last3 + 1.0),
        "lvl_med": math.log10(med_recent + 1.0),
        "drift": drift,
        # Model B adds: spike guard + snapshot context.
        "gratio": math.log((last3 + 1.0) / (first3 + 1.0)),
        "spike": (max(recent) / sum_recent) if sum_recent > 0 else 0.0,
        "last_log": math.log((dv[-1] + 1.0) / (med_recent + 1.0)),
        "peak_ratio": (dv[-1] / peak) if peak > 0 else 0.0,
        "since_peak": (n - 1 - peak_idx) / 7.0,
        "cv7": statistics.pstdev(recent) / (mean_recent + 1.0),
        "fav": fav_ratio,
        "sess": session / 10.0,
        "logvis": math.log10(visits + 1.0),
        "age": math.log10(days),
        "young": max(0.0, 1.0 - days / 14.0),
        "act": len(nz) / n,
        "slope_x_fav": slope_all * fav_ratio * 10.0,
        "slope_x_sess": slope_all * session / 10.0,
    }


def logistic(model, bias, feats):
    s = bias
    for name, w, mu, sd in model:
        s += w * (feats[name] - mu) / sd
    s = max(-30.0, min(30.0, s))
    return 1.0 / (1.0 + math.exp(-s))


def breakout_probability(feats):
    """Ensemble: the 50/50 average of Model A and Model B, shrunk."""
    p = 0.5 * logistic(MODEL_A, MODEL_A_BIAS, feats) \
        + 0.5 * logistic(MODEL_B, MODEL_B_BIAS, feats)
    return min(SHRINK * p, 0.999)


def pb_dist(probs):
    """Poisson-binomial distribution of a sum of independent Bernoulli
    trials, truncated: index k < 10 is P(N = k), index 10 is P(N >= 10)."""
    dist = [1.0] + [0.0] * MAX_PICKS
    for p in probs:
        nd = [0.0] * (MAX_PICKS + 1)
        nd[0] = dist[0] * (1.0 - p)
        for k in range(1, MAX_PICKS):
            nd[k] = dist[k] * (1.0 - p) + dist[k - 1] * p
        nd[MAX_PICKS] = dist[MAX_PICKS] + dist[MAX_PICKS - 1] * p
        dist = nd
    return dist


def expected_score(ranked_probs, k):
    """Exact expected competition score of answering with the first k
    of the ranked probabilities (all eligible games' probabilities are
    in ranked_probs, in ranked order)."""
    # Joint distribution of (hits among the picks, weighted hit sum).
    joint = {(0, 0.0): 1.0}
    for i in range(k):
        p = ranked_probs[i]
        nj = {}
        for (na, s), pr in joint.items():
            key = (na, s)
            nj[key] = nj.get(key, 0.0) + pr * (1.0 - p)
            key = (na + 1, s + RANK_W[i])
            nj[key] = nj.get(key, 0.0) + pr * p
        joint = nj
    dist_rest = pb_dist(ranked_probs[k:])
    total = 0.0
    for (na, s), pa in joint.items():
        if pa == 0.0:
            continue
        for nb in range(MAX_PICKS + 1):
            pb = dist_rest[nb]
            if pb == 0.0:
                continue
            if k == 0:
                if na + nb == 0:
                    total += pa * pb  # empty answer, empty week: score 1
            else:
                m = max(k, min(na + nb, MAX_PICKS))
                total += pa * pb * (s / RANK_SUM[m])
    return total


def choose_k(ranked_probs):
    best_k = 0
    best_e = -1.0
    for k in range(0, min(MAX_PICKS, len(ranked_probs)) + 1):
        e = expected_score(ranked_probs, k)
        if e > best_e:
            best_e = e
            best_k = k
    return best_k


def solve(snap):
    games = snap.get("games") or []
    drift = snapshot_drift(games)
    scored = []
    for g in games:
        if (g.get("visits") or 0) >= ELIGIBLE_MAX_VISITS:
            continue
        feats = game_features(g, drift)
        scored.append((g.get("id"), breakout_probability(feats)))
    # Rank by probability, ties broken by id: fully deterministic.
    scored.sort(key=lambda t: (-t[1], t[0]))
    probs = [p for _, p in scored]
    k = choose_k(probs)
    return [gid for gid, _ in scored[:k]]


def process_file(in_path, out_path):
    with open(in_path, "rb") as f:
        snap = json.loads(f.read().decode("utf-8-sig"))
    picks = solve(snap)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(json.dumps({"ranked": picks}) + "\n")


def main(argv):
    if len(argv) >= 3:
        process_file(argv[1], argv[2])
        return 0
    if len(argv) == 2 and os.path.isdir(argv[1]):
        in_dir = argv[1]
        out_dir = "/output"
    else:
        in_dir = "/input"
        out_dir = "/output"
    os.makedirs(out_dir, exist_ok=True)
    for name in sorted(os.listdir(in_dir)):
        if name.endswith(".in"):
            process_file(os.path.join(in_dir, name),
                         os.path.join(out_dir, name[:-3] + ".out"))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
