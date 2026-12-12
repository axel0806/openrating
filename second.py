"""Side-specific reconstruction of player probability transfers."""

import json
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.sparse import coo_matrix
from scipy.special import expit

from replay import load_all
from swing import closing_shares, features, normalize, probability, states

BASE = json.loads(Path(__file__).with_name("model.json").read_text())
SHARES = {
    "damage": 0.57,
    "flash": 0.09,
    "trade": 0.4,
    "trade_damage": 0.37,
    "tk": 0.5,
    "t_alive": 0.0,
    "t_dead": 0.0,
    "t_credit": 0.0,
    "ct_alive": 0.0,
    "ct_dead": 0.0,
    "ct_cost": 0.0,
}


def variables(s):
    level, t, c, b, bt, bc = s

    def tier(v):
        return 0 if v < 1000 else 1 if v < 3290 else 2

    i, j = tier(bt), tier(bc)
    d = t - c
    l = (10 - t - c) / 8
    return {
        "state": (f"{t}{c}{b}", 0.20),
        "map": (level, 0.12),
        "buy": (f"{i}{j}", 0.45),
        "buylate": (f"{i}{j}", 0.6 * l),
        "buyplant": (f"{i}{j}", 0.5 * b),
        "mapbuy": (f"{level}{i}{j}", 0.1),
        "buydiff": (f"{i}{j}", 0.15 * d),
        "mapplant": (level, 0.12 * b),
        "maplate": (level, 0.12 * l),
    }


def basis(s):
    return {k + ":" + v: w for k, (v, w) in variables(s).items()}


def seed_logit(s):
    s = (*s[:4], *[3200 if 3250 <= v < 3290 else v for v in s[4:]])
    return np.dot(BASE["weights"], [1, *features(s)])


def sides():
    return (
        pd.read_csv("observations.csv")
        .query("side!='all'")
        .set_index(["match", "map", "player", "side"])
        .sort_index()
    )


def distributions(r, alive, paid, cost, side):
    team = r["teams"][side].keys()
    even = normalize({p: 1 for p in team})
    extra = (
        {"credit": normalize({p: paid[p] for p in team}) or even}
        if side == "t"
        else {"cost": normalize({p: cost[p] for p in team}) or even}
    )
    return dict(
        all=even,
        alive=normalize({p: 1 for p in team & alive}) or even,
        dead=normalize({p: 1 for p in team - alive}) or even,
        **extra,
    )


def prediction(cfg):
    """Return a cached probability function with a fallback for unseen states."""
    coef = cfg["adjustments"]

    @lru_cache(maxsize=100000)
    def predict(s):
        if s[2] == 0:
            return 1.0
        if s[1] == 0:
            return 0.0
        return float(
            expit(seed_logit(s) + sum(coef.get(k, 0) * v for k, v in basis(s).items()))
        )

    return predict


def trade_event(e, past, window, order="first"):
    candidates = (
        k
        for k in (past if order == "first" else reversed(past))
        if k["killer"] == e["victim"] and e["tick"] - k["tick"] <= 64 * window
    )
    return next(candidates, None)


def transfers(level, r, predict, shares, window, order="first"):
    """Yield signed transfers in units of one change in team win probability.

    The base contribution and changes per parameter keep the same accounting
    rules in calibration and on raw demos. Earlier credit sets the distribution
    for plants and the round end.
    """
    team = {p: s for s in r["teams"] for p in r["teams"][s]}
    winners = set(r["teams"][r["winner"]])
    paid = Counter()
    cost = Counter()
    past = []
    clutch = {}
    old = None
    for s, e, alive in states(level, r):
        if len(winners & alive) == 1 and alive - winners:
            clutch = {next(iter(winners & alive)): 1}
        if old is None:
            old = s
            continue
        terms = []
        if e is None:
            for side, sign in [("t", 1), ("ct", -1)]:
                pools = distributions(r, alive, paid, cost, side)
                for p, w in pools.pop("all").items():
                    terms.append(("base", p, sign * w))
                    for mode, group in pools.items():
                        terms.append(
                            (side + "_" + mode, p, sign * (group.get(p, 0) - w))
                        )
            yield old, s, 1, terms, None
            paid.clear()
        elif e["killer"]:
            sign = 1 if team[e["killer"]] == "t" else -1
            killer = e["killer"]
            terms = [("base", e["victim"], -1), ("base", killer, 1)]
            trade = trade_event(e, past, window, order)
            if trade:
                terms.extend([("trade", trade["victim"], 1), ("trade", killer, -1)])
            if e["flash"]:
                terms.extend([("flash", e["flash"], 1), ("flash", killer, -1)])
            pool = "trade_damage" if trade else "damage"
            for p, w in normalize(e["damage"]).items():
                if p != killer:
                    terms.extend([(pool, p, w), (pool, killer, -w)])
            delta = max(0, sign * (predict(s) - predict(old)))
            for key, p, val in terms:
                if p != e["victim"]:
                    paid[p] += val * shares.get(key, 1) * delta
            cost[e["victim"]] += delta
            past.append(e)
            yield old, s, sign, terms, e
        elif e.get("friendly"):
            terms = [
                ("base", e["victim"], -1),
                ("tk", e["victim"], 1),
                ("tk", e["friendly"], -1),
            ]
            yield old, s, 1 if team[e["victim"]] == "ct" else -1, terms, e
        old = s
    losers = alive - winners
    if losers:
        t = r["winner"] == "t"
        terms = [
            ("base", p, w) for p, w in closing_shares(r, alive, paid, clutch).items()
        ]
        terms.extend(("base", p, -1 / len(losers)) for p in losers)
        yield old, (level, int(t), int(not t), 0, 0, 0), 1 if t else -1, terms, None


def ledger(level, r, predict, cfg, trace=None):
    balance = Counter()
    shares = cfg["shares"]
    for old, s, sign, terms, e in transfers(level, r, predict, shares, cfg["window"]):
        before, after = predict(old), predict(s)
        delta = max(0, sign * (after - before))
        credit = Counter()
        for key, p, val in terms:
            credit[p] += shares.get(key, 1) * val
        for p, w in credit.items():
            balance[p] += w * delta
        if trace is not None:
            if e:
                tick = e["tick"]
                actor = e["killer"] or e["friendly"]
                label = f"{actor} -> {e['victim']}"
                if not e["killer"]:
                    label += " (friendly)"
            elif s[3]:
                tick, label = r["plant"], "Plant"
            else:
                tick, label = r["end"], "Round settlement"
            trace.append(
                (
                    tick,
                    before,
                    after,
                    label,
                    {p: w * delta * 100 for p, w in credit.items() if w},
                )
            )
    return balance


def score(level, rounds, cfg):
    f = prediction(cfg)
    total = Counter()
    for r in rounds:
        total.update(ledger(level, r, f, cfg))
    return {p: 100 * v / len(rounds) for p, v in total.items()}


def compile_transfers(games, truth, window=6, order="first", prior=None):
    entries = {k: [] for k in ["base", *SHARES]}
    steps = []
    ids = {}
    index = {k: i for i, k in enumerate(truth.index)}
    initial = prediction(prior) if prior else probability(BASE["weights"])
    shares = prior["shares"] if prior else BASE["shares"]
    for (m, l), rs in games.items():
        for r in rs:
            team = {p: s for s in r["teams"] for p in r["teams"][s]}
            for a, b, sgn, terms, _ in transfers(l, r, initial, shares, window, order):
                steps.append(
                    (ids.setdefault(a, len(ids)), ids.setdefault(b, len(ids)), sgn)
                )
                for key, p, value in terms:
                    if value:
                        entries[key].append(
                            (index[m, l, p, team[p]], len(steps) - 1, value)
                        )
    matrices = []
    for group in entries.values():
        a, b, v = zip(*group)
        matrices.append(coo_matrix((v, (a, b)), shape=(len(truth), len(steps))).tocsr())
    start = np.array(
        [40 if s[2] == 0 else -40 if s[1] == 0 else seed_logit(s) for s in ids]
    )
    X = pd.DataFrame([basis(s) if s[1] * s[2] else {} for s in ids]).fillna(0)
    return matrices, start, X, np.array(steps).T


def fit(data, truth, reg=0.30, mask=None, fixed=None):
    matrices, start, X, (pre, post, sgn) = data
    if mask is None:
        mask = np.ones(len(truth), bool)
    fixed = fixed or {}
    y = truth.swing.values * truth.rounds.values / 100
    weight = 10 / truth.rounds.values
    n = len(SHARES)
    init = np.array(list(SHARES.values()))
    limits = [(fixed[k], fixed[k]) if k in fixed else (0, 1) for k in SHARES]
    names = X.columns
    X = coo_matrix(X.values).tocsr()

    def objective(x):
        p = expit(start + X @ x[n:])
        changes = sgn * (p[post] - p[pre])
        delta = np.maximum(0, changes)
        parts = np.stack([m @ delta for m in matrices], axis=1)
        mix = np.r_[1, x[:n]]
        err = parts @ mix - y
        q = weight * mask * err
        loss = q @ err
        grad = np.zeros_like(x)
        grad[:n] = q @ parts[:, 1:]
        gd = sum((mat.T @ q) * v for mat, v in zip(matrices, mix) if v)
        ds = gd * sgn * (changes > 0)
        gp = np.bincount(post, ds, len(p)) - np.bincount(pre, ds, len(p))
        grad[n:] = X.T @ (gp * p * (1 - p))
        scales = np.r_[
            np.array([0.15, 0.15, 0.15, 0.15, 0.5, 1, 1, 1, 1, 1, 1]),
            np.ones(X.shape[1]),
        ]
        diff = x - np.r_[init, np.zeros(X.shape[1])]
        loss += reg**2 * np.sum((diff / scales) ** 2)
        grad += reg**2 * diff / scales**2
        for js in [[0, 1], [1, 2, 3], [5, 6, 7], [8, 9, 10]]:
            excess = max(0, x[js].sum() - 1)
            loss += 10 * excess**2
            grad[js] += 10 * excess
        return loss, 2 * grad

    opt = minimize(
        objective,
        np.r_[init, np.zeros(X.shape[1])],
        jac=True,
        method="L-BFGS-B",
        bounds=limits + [(None, None)] * X.shape[1],
        options={"maxiter": 600, "ftol": 1e-11},
    )
    coefs = opt.x[:n]
    for js in [[0, 1], [1, 2, 3], [5, 6, 7], [8, 9, 10]]:
        coefs[js] /= max(1, coefs[js].sum())
    if not opt.success:
        raise RuntimeError(opt.message)
    return {
        "shares": dict(zip(SHARES, coefs)),
        "adjustments": dict(zip(names, opt.x[n:])),
    }


def fast(data, cfg, truth):
    matrices, start, X, (pre, post, sgn) = data
    p = expit(
        start + X.values @ np.array([cfg["adjustments"].get(k, 0) for k in X.columns])
    )
    delta = np.maximum(0, sgn * (p[post] - p[pre]))
    vals = sum((m @ delta) * v for m, v in zip(matrices, [1, *cfg["shares"].values()]))
    return pd.Series(vals * 100 / truth.rounds.values, index=truth.index)


def training():
    g = load_all(matches=range(2394971, 2395003))
    d = sides().query("match>=2394971")
    return g, d
