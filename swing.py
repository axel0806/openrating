"""Independent event-level estimator. Values internally are probabilities."""

import math
from collections import Counter
from functools import lru_cache

from sklearn.linear_model import LogisticRegression

MAPS = ["anubis", "mirage", "dust2", "inferno", "overpass", "ancient", "nuke"]
T, CT = "t", "ct"


def features(state):
    level, t, c, plant, buy_t, buy_c = state

    # Relative value matters most when players are still alive. Saturate at a full buy.
    def bucket(avg):
        return 700 if avg < 1000 else 2200 if avg < 3250 else 4500

    a, b = bucket(buy_t), bucket(buy_c)
    # Equal, eco vs partial, partial vs full, eco vs full.
    econ = math.copysign({0: 0, 1500: 0.1, 2300: 0.28, 3800: 1}[abs(a - b)], a - b)
    diff = t - c
    late = (10 - t - c) / 8
    base = [
        diff,
        diff * late,
        late,
        plant,
        plant * late,
        plant * diff,
        econ,
        econ * late,
        econ * plant,
        0.12 * econ * diff**2,
        *[0.35 * (level == m) for m in MAPS],
        0.08 * diff**3,
        0.4 * diff * late**2,
        0.3 * abs(diff),
        0.4 * plant * abs(diff),
        0.08 * econ**2 * diff,
        0.35 * late**2,
    ]

    return base


def states(level, r):
    sides = {p: s for s in [T, CT] for p in r["teams"][s]}
    alive = set(sides)
    buys = [sum(r["teams"][s].values()) / 5 for s in [T, CT]]
    planted = False

    def snapshot():
        t = sum(sides[p] == T for p in alive)
        return level, t, len(alive) - t, int(planted), *buys

    yield snapshot(), None, alive.copy()
    for e in r["events"]:
        if e["tick"] > r["end"]:
            break
        if not planted and r["plant"] and e["tick"] > r["plant"]:
            planted = True
            yield snapshot(), None, alive.copy()
        if planted and not e.get("defusing", False):
            remaining = 40 - (e["tick"] - r["plant"]) / 64
            if remaining < (5 if e["kit"] else 10) and r["winner"] == T:
                break
        if e["victim"] not in alive:
            continue
        alive.remove(e["victim"])
        yield snapshot(), e, alive.copy()
        _, t, c, *_ = snapshot()
        if c == 0 or (t == 0 and not planted):
            return
    if not planted and r["plant"]:
        planted = True
        yield snapshot(), None, alive.copy()


def train(games):
    X, y = [], []
    for (_, level), rounds in games.items():
        for r in rounds:
            for state, _, _ in states(level, r):
                if state[1] and state[2]:
                    X.append(features(state))
                    y.append(int(r["winner"] == T))
    model = LogisticRegression(max_iter=500, tol=1e-9).fit(X, y)
    return [model.intercept_[0], *model.coef_[0]]


def probability(weights):
    @lru_cache(maxsize=100000)
    def predict(state):
        _, t, c, _plant, *_ = state
        if c == 0:
            return 1.0
        if t == 0:
            return 0.0
        x = sum(a * b for a, b in zip(weights, [1, *features(state)], strict=True))
        return 1 / (1 + math.exp(-x))

    return predict


def normalize(values):
    total = sum(values.values())
    return {p: w / total for p, w in values.items() if w > 0} if total else {}


def split_kill(e, previous, damage, flash, trade, trade_damage, window):
    """Return fractions for the killer, damage contributors, flash and traded teammate."""
    killer = e["killer"]
    shares = Counter({killer: 1.0})

    def give(w, distribution):
        if distribution:
            shares[killer] -= w
            for p, f in distribution.items():
                shares[p] += w * f

    if e["flash"]:
        give(flash, {e["flash"]: 1})
    for other in reversed(previous):
        if e["tick"] - other["tick"] > 64 * window:
            break
        if e["victim"] == other["killer"]:
            damage = trade_damage
            give(trade, {other["victim"]: 1})
            break
    give(damage, normalize(e["damage"]))
    return shares


def closing_shares(r, alive, credit, clutch):
    winners = set(r["teams"][r["winner"]])
    groups = [
        (1, clutch),
        (2, {p: v for p, v in credit.items() if p in winners}),
        (1, {r["defuser"]: 1} if r["defuser"] in winners else {}),
        (1, {p: 1 for p in alive & winners}),
    ]
    pooled = Counter()
    for w, values in groups:
        for p, f in normalize(values).items():
            pooled[p] += w * f
    return normalize(pooled or {p: 1 for p in winners})


def score_round(
    level,
    r,
    predict,
    damage,
    flash,
    trade,
    trade_damage,
    window,
    plant_share=0,
    terminal=True,
    friendly_share=0.5,
    trace=None,
):
    balance = Counter()
    paid = Counter()
    past = []
    clutch = {}
    before = None
    winners = set(r["teams"][r["winner"]])
    for state, e, alive in states(level, r):
        after = predict(state)
        if len(alive & winners) == 1 and alive - winners:
            clutch = {next(iter(alive & winners)): 1}
        if e is None:
            paid.clear()
            if before is not None and plant_share:
                bonus = max(0, after - before) * plant_share
                for p in alive:
                    balance[p] += (
                        bonus / state[1] if p in r["teams"][T] else -bonus / state[2]
                    )
        elif e["killer"]:
            sign = 1 if e["killer"] in r["teams"][T] else -1
            delta = max(0, (after - before) * sign)
            shares = split_kill(e, past, damage, flash, trade, trade_damage, window)
            for p, f in shares.items():
                balance[p] += delta * f
                paid[p] += delta * f
            balance[e["victim"]] -= delta
            past.append(e)
            if trace is not None:
                trace.append(
                    (e["tick"], before, after, e["killer"], e["victim"], dict(shares))
                )
        elif e.get("friendly") and friendly_share is not None:
            sign = -1 if e["victim"] in r["teams"][T] else 1
            cost = max(0, (after - before) * sign)
            balance[e["friendly"]] -= friendly_share * cost
            balance[e["victim"]] -= (1 - friendly_share) * cost
            if trace is not None:
                trace.append((e["tick"], before, after, e["friendly"], e["victim"], {}))
        before = after
    losers = alive - winners
    if losers and terminal:
        remainder = 1 - before if r["winner"] == T else before
        for p, f in closing_shares(r, alive, paid, clutch).items():
            balance[p] += remainder * f
        for p in losers:
            balance[p] -= remainder / len(losers)
    return balance


def score_map(level, rounds, predict, **options):
    net = Counter()
    for r in rounds:
        net.update(score_round(level, r, predict, **options))
    return {p: 100 * v / len(rounds) for p, v in net.items()}
