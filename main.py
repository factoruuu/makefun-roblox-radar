#!/usr/bin/env python3
"""Undervisited Radar: rank the next Roblox breakout.

Reads each snapshot from /input/<id>.in and writes {"ranked": [...]} to
/output/<id>.out (at most 10 ids of games with visits < 25,000, likeliest
breakout first). Pure standard library, fully deterministic.

Model: an equal-weight ensemble of two logistic regressions fitted on
the 12 public practice snapshots (L2-regularized, seed-averaged, weights
frozen below). Both score a game by a robust 30-day projection: daily
visits are winsorized at 2x/3x their median (kills one-day spikes), a
log-linear slope is extrapolated with quality-dependent decay (favorites
share and session length set the decay), and terminal spikes are barred
from projecting growth. Snapshot-level features (established-game
drift, growth breadth, median trend) let the models sense the kind of
week. The ensemble beat either model alone in leave-one-out validation
on the practice snapshots (6.28 vs 6.08 and 5.48 of 12). The list length
is chosen by a Poisson-binomial calculation that maximizes the expected
contest score, so quiet/none weeks yield short or empty lists.
"""

import json
import math
import os
import statistics as st
import sys

# --- Frozen parameters, model A (11 features, fit3 pipeline) ---
WA = [-4.349673245458612, 1.032462080368681, 0.3221363898604077,
      0.15071104735631813, -0.05670616485638213, -0.01977208405299355,
      -0.10898787679011403, 0.10176943175697108, 0.10994503747792073,
      0.3409356181830243, 0.36542557437290224]
MUA = [0.0, -2.2954830812811227, 0.5246721000601701, 1.3898709677419345,
       0.16516129032258065, 0.8522580645161282, 0.8060290587825609,
       0.9163258326921748, 1.0856614294305749, 0.274838709677419,
       0.024327369363406685]
SDA = [1.0, 1.3152699745765881, 0.298469749266367, 0.7748135707201969,
       0.37132605416475445, 0.2876971381497669, 0.13149902098839392,
       0.781923796487478, 0.16071943620337675, 0.09730011059223632,
       0.13270102044958568]

# --- Frozen parameters, model B (17 features, fit5 v3 pipeline) ---
WB = [-4.650284114133753, 0.7772021783727022, 0.33856876020738147,
      0.17496333858640647, 0.06743715006472796, -0.1504820040133392,
      0.05221674099665874, -0.022054778552941984, -0.10251863163028559,
      0.3947657693033284, 0.3367286979371562, -7.103957831418515e-11,
      0.06514945152316154, 0.26609065603894166, 0.29156178139175154,
      0.03608055790937642, 0.19855852928524106]
MUB = [0.0, -2.320475277985575, 0.5246721000601701, 1.3898709677419345,
       0.16516129032258065, 0.8522580645161282, 0.8060290587825609,
       0.9163258326921748, 0.8302274094023829, 0.006942831986642526,
       0.08686109175180798, 0.0, 1.0856614294305749, 0.274838709677419,
       0.024327369363406685, 0.20590270507484632, 0.058924731182795696]
SDB = [1.0, 1.3002369405850849, 0.298469749266367, 0.7748135707201969,
       0.37132605416475445, 0.2876971381497669, 0.13149902098839392,
       0.781923796487478, 0.5583092855754067, 0.07469102310836796,
       0.4957617342333597, 1.0, 0.16071943620337675, 0.09730011059223632,
       0.13270102044958568, 0.18319944135857952, 0.23548377276965204]

# Projection constants (shared by both pipelines).
P_DAMP, P_SMIN, P_SMAX = 0.8, -0.04, 0.13
P_LAUNCH_S, P_SPIKE_CUT = 0.10, 4.0
P_RHO, P_RHO_Q = 0.965, 0.01

ELIGIBLE_MAX = 25000
TARGET = 100000.0


def _median(xs):
    return st.median(xs) if xs else 0.0


def _daily(g):
    d = [float(x) for x in (g.get('daily_visits') or [])]
    return d if d else [0.0]


def snapshot_ctx(games):
    """Platform drift: last-7-days vs first-7-days daily totals, overall
    and for established games (>= 25k visits) only."""
    days = len(_daily(games[0])) if games else 14
    tot = []
    for j in range(days):
        s = 0.0
        for g in games:
            d = _daily(g)
            if j < len(d):
                s += d[j]
        tot.append(s)
    a, b = st.mean(tot[:7]), st.mean(tot[-7:])
    drift = b / a if a > 0 else 1.0
    est = [g for g in games if float(g.get('visits', 0)) >= ELIGIBLE_MAX]
    if est:
        te = []
        for j in range(days):
            s = 0.0
            for g in est:
                d = _daily(g)
                if j < len(d):
                    s += d[j]
            te.append(s)
        a2, b2 = st.mean(te[:7]), st.mean(te[-7:])
        drift_est = b2 / a2 if a2 > 0 else 1.0
    else:
        drift_est = drift
    return {'drift': drift, 'drift_est': drift_est}


def game_features(g):
    """Per-game shape features used by the snapshot stats and model B."""
    d = _daily(g)
    act_idx = [i for i, v in enumerate(d) if v > 0]
    act = [d[i] for i in act_idx]
    nact = len(act)
    prior = d[:-1]
    pos_prior = [v for v in prior if v > 0]
    med_prior = _median(pos_prior) if pos_prior else 0.0
    last = d[-1]
    spike_last = 1.0 if (med_prior > 0 and last > 3.0 * med_prior
                         and last > 300) else 0.0
    if nact >= 4:
        k = max(1, nact // 3)
        head = st.mean(act[:k])
        tail = st.mean(act[-k:])
        trend = math.log((tail + 5.0) / (head + 5.0))
    elif nact >= 2:
        trend = math.log((act[-1] + 5.0) / (act[0] + 5.0))
    else:
        trend = 0.0
    tot14 = sum(d)
    spike_share = (max(d) / tot14) if tot14 else 0.0
    return {
        'trend': max(-2.5, min(2.5, trend)),
        'spike_last': spike_last,
        'spike_share': spike_share,
    }


def snap_stats(games):
    """Breadth/median trend over eligible games: how widely growth is
    spread across the snapshot (viral weeks score high)."""
    trends = []
    for g in games:
        if float(g.get('visits', 0)) >= ELIGIBLE_MAX:
            continue
        trends.append(game_features(g)['trend'])
    if not trends:
        return {'breadth': 0.0, 'med_trend': 0.0}
    return {
        'breadth': sum(1 for t in trends if t > 0.3) / len(trends),
        'med_trend': st.median(trends),
    }


def robust(g, cap_mult):
    """Winsorized level/slope/trend + spike measures. cap_mult is 3.0
    for model A's pipeline and 2.0 for model B's (with spike_ratio)."""
    d = _daily(g)
    act = [v for v in d if v > 0]
    nact = len(act)
    if nact == 0:
        return dict(lvl=0.0, slope=0.0, trend=0.0, spike_recent=0.0,
                    spike_ratio=0.0, nact=0, act_mean=0.0)
    med_all = st.median(act)
    cap = max(cap_mult * med_all, 50.0)
    w = [min(v, cap) for v in d]
    lvl = st.mean(w[-3:])
    xs = [i for i, v in enumerate(d) if v > 0]
    slope = 0.0
    if len(xs) >= 3:
        ys = [math.log(w[i]) for i in xs]
        mx, my = st.mean(xs), st.mean(ys)
        den = sum((x - mx) ** 2 for x in xs)
        if den:
            slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den
    if nact >= 4:
        h = nact // 2
        trend = math.log((st.median(act[-h:]) + 5.0)
                         / (st.median(act[:h]) + 5.0))
    else:
        trend = 0.0
    base = st.median(d[-10:-3]) if nact >= 5 else med_all
    spike_recent = max(d[-3:]) / (base + 10.0)
    spike_ratio = max(d[-3:]) / (med_all + 10.0)
    return dict(lvl=lvl, slope=slope, trend=trend,
                spike_recent=spike_recent, spike_ratio=spike_ratio,
                nact=nact, act_mean=st.mean(act))


def project30(g, rs):
    """Projected visits over the next 30 days: winsorized level grown at
    the damped log-slope, the growth factor decaying geometrically at a
    rate set by staying power (favorites share, session length). A
    terminal spike (recent max >> base) is barred from growing."""
    if rs['nact'] == 0:
        return 0.0
    visits = float(g.get('visits', 0))
    fav = float(g.get('favorites', 0)) / max(visits, 1.0)
    sess = float(g.get('avg_session_min', 0))
    if rs['nact'] <= 4:
        level, s = rs['act_mean'], P_LAUNCH_S
    else:
        level = rs['lvl']
        s = rs['slope'] * P_DAMP
        if rs['trend'] < 0 and s > 0:
            s *= 0.4
    s = max(P_SMIN, min(P_SMAX, s))
    if rs['spike_recent'] > P_SPIKE_CUT:
        s = min(s, 0.0)
    rho = max(0.90, min(0.995, P_RHO + P_RHO_Q
                         * ((fav - 0.05) * 10 + (sess - 13) / 10)))
    proj, gs = 0.0, 1.0
    for t in range(30):
        gs *= math.exp(s * (rho ** t))
        proj += level * gs / math.exp(s)
    return proj


def _sigmoid(z):
    z = max(-30.0, min(30.0, z))
    return 1.0 / (1.0 + math.exp(-z))


def _logit(x, w, mu, sd):
    return _sigmoid(sum(w[i] * (x[i] - mu[i]) / sd[i]
                        for i in range(len(w))))


def prob_a(g, ctx, ss, rs_a):
    visits = float(g.get('visits', 0))
    pf = visits + project30(g, rs_a)
    fav = float(g.get('favorites', 0)) / max(visits, 1.0)
    x = [
        1.0,
        math.log(max(pf, 1.0) / TARGET),
        fav * 10.0,
        float(g.get('avg_session_min', 0)) / 10.0,
        1.0 if float(g.get('days_since_release', 999)) <= 7 else 0.0,
        rs_a['nact'] / 14.0,
        math.log1p(visits) / 10.0,
        math.log1p(rs_a['spike_recent']),
        ctx['drift_est'],
        ss['breadth'],
        ss['med_trend'],
    ]
    return _logit(x, WA, MUA, SDA)


def prob_b(g, ctx, ss, rs_b):
    visits = float(g.get('visits', 0))
    pf = visits + project30(g, rs_b)
    fav = float(g.get('favorites', 0)) / max(visits, 1.0)
    f1 = game_features(g)
    x = [
        1.0,
        math.log(max(pf, 1.0) / TARGET),
        fav * 10.0,
        float(g.get('avg_session_min', 0)) / 10.0,
        1.0 if float(g.get('days_since_release', 999)) <= 7 else 0.0,
        rs_b['nact'] / 14.0,
        math.log1p(visits) / 10.0,
        math.log1p(rs_b['spike_recent']),
        math.log1p(rs_b['spike_ratio']),
        rs_b['slope'],
        rs_b['trend'],
        0.0,  # growth_recent: constant 0 in the fitted pipeline
        ctx['drift_est'],
        ss['breadth'],
        ss['med_trend'],
        f1['spike_share'],
        f1['spike_last'],
    ]
    return _logit(x, WB, MUB, SDB)


_RANK_W = [1.0 / math.log2(i + 2) for i in range(10)]


def _wsum(n):
    return sum(_RANK_W[:n])


def choose_k(ps):
    """Pick the list length maximizing expected contest score under a
    Poisson-binomial model of the sorted breakout probabilities."""
    dist = [1.0] + [0.0] * 10
    for p in ps:
        nd = [0.0] * 11
        for t in range(11):
            nd[t] += dist[t] * (1 - p)
            if t < 10:
                nd[t + 1] += dist[t] * p
            else:
                nd[t] += dist[t] * p
        dist = nd
    best_k, best_e = 0, dist[0]  # empty list scores 1 iff no breakouts
    gain_prefix = [0.0]
    for i, p in enumerate(ps[:10]):
        gain_prefix.append(gain_prefix[-1] + p * _RANK_W[i])
    while len(gain_prefix) < 11:
        gain_prefix.append(gain_prefix[-1])
    for k in range(1, min(10, len(ps)) + 1):
        e = 0.0
        for t in range(11):
            if dist[t] == 0:
                continue
            e += dist[t] * gain_prefix[k] / _wsum(max(k, min(t, 10)))
        if e > best_e:
            best_e, best_k = e, k
    return best_k


def rank_snapshot(snap):
    games = snap.get('games') or []
    if not games:
        return []
    ctx = snapshot_ctx(games)
    ss = snap_stats(games)
    scored = []
    for g in games:
        if float(g.get('visits', 0)) >= ELIGIBLE_MAX:
            continue
        gid = g.get('id')
        if not isinstance(gid, str):
            continue
        pa = prob_a(g, ctx, ss, robust(g, 3.0))
        pb = prob_b(g, ctx, ss, robust(g, 2.0))
        scored.append(((pa + pb) / 2.0, gid))
    scored.sort(key=lambda t: (-t[0], t[1]))
    k = choose_k([p for p, _ in scored])
    return [gid for _, gid in scored[:k]]


def main():
    in_dir = sys.argv[1] if len(sys.argv) > 1 else '/input'
    out_dir = sys.argv[2] if len(sys.argv) > 2 else '/output'
    os.makedirs(out_dir, exist_ok=True)
    for name in sorted(os.listdir(in_dir)):
        if not name.endswith('.in'):
            continue
        with open(os.path.join(in_dir, name), encoding='utf-8-sig') as f:
            snap = json.load(f)
        ranked = rank_snapshot(snap)
        out_name = name[:-3] + '.out'
        with open(os.path.join(out_dir, out_name), 'w',
                  encoding='utf-8') as f:
            f.write(json.dumps({'ranked': ranked}) + '\n')


if __name__ == '__main__':
    main()
