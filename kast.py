"""Count KAST rounds under every possible phase of a whole-second clock."""

from collections import Counter

import numpy as np

HZ = 64
PHASES = np.arange(HZ)
FULL = np.ones(HZ, dtype=bool)


def eligible(previous, tick):
    """Vector of trade decisions under 64 different seconds boundaries."""
    elapsed = tick - previous
    if elapsed <= 5 * HZ:
        return FULL
    if elapsed >= 6 * HZ:
        return ~FULL
    return (tick + PHASES) // HZ - (previous + PHASES) // HZ <= 5


def round_flags(r):
    side = {p: s for s in r["teams"] for p in r["teams"][s]}
    dead = set()
    got = set()
    trades = {}
    past = []
    for e in r["events"]:
        v = e["victim"]
        if e.get("world"):
            continue
        dead.add(v)
        assist = e["assist"]
        if assist in side and side[assist] != side[v] and e.get("friendly") != v:
            got.add(assist)
        a = e["killer"]
        if not a:
            continue
        got.add(a)
        # One return kill can cover at most one earlier teammate per phase.
        available = FULL
        for other in past:
            if other["killer"] != v:
                continue
            phases = eligible(other["tick"], e["tick"])
            trades[other["victim"]] = available & phases
            available = available & ~phases
        past.append(e)
    return {
        p: FULL if p in got or p not in dead else trades.get(p, ~FULL) for p in side
    }


def counts(rounds):
    out = {}
    for r in rounds:
        for p, flags in round_flags(r).items():
            out.setdefault(p, np.zeros(HZ, dtype=int))[:] += flags
    return out


def summary(values, n):
    """Most frequent qualifying round count, with the range over clock phases."""
    distribution = Counter(values.tolist())
    mode = max(distribution, key=lambda k: (distribution[k], k))
    return {
        "kast": 100 * mode / n,
        "min_kast": 100 * int(values.min()) / n,
        "max_kast": 100 * int(values.max()) / n,
    }
