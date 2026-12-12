"""Evaluate the frozen model and alternative probability tables on IEM Rio."""

import json
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from openrating import (
    RIO_IDS,
    TRAIN_IDS,
    analyze,
    load_model,
    player_rating,
    side_groups,
)
from performance import rating, summarize
from replay import load_all
from second import ledger, prediction, score
from study import show
from swing import MAPS, states


def live(games):
    for (m, level), rs in games.items():
        for r in rs:
            for s, _, _ in states(level, r):
                if s[1] and s[2]:
                    yield s, int(r["winner"] == "t")


def cell(s):
    def tier(v):
        return 0 if v < 1000 else 1 if v < 3290 else 2

    return *s[:4], tier(s[4]), tier(s[5])


def empirical(games, prior):
    counts = defaultdict(Counter)
    for s, win in live(games):
        key = cell(s)
        counts[key][win] += 1
        counts[key[1:]][win] += 1

    def make(local_weight):
        @lru_cache(maxsize=100000)
        def estimate(s):
            if not s[1] or not s[2]:
                return prior(s)
            k = cell(s)
            pooled = counts[k[1:]]
            local = counts[k]
            # Start from observed event frequencies, with shrinkage for rare situations.
            global_rate = (pooled[1] + 20 * prior(s)) / (sum(pooled.values()) + 20)
            if local_weight is None:
                return global_rate
            return (local[1] + local_weight * global_rate) / (
                sum(local.values()) + local_weight
            )

        return estimate

    return counts, make


def transfer_map(level, rs, predict, cfg):
    total = Counter()
    for r in rs:
        total.update(ledger(level, r, predict, cfg))
    return {p: 100 * v / len(rs) for p, v in total.items()}


def main():
    train = load_all(matches=TRAIN_IDS)
    test = load_all(matches=RIO_IDS)
    assert len(train) == 179 and len(test) == 70, "Run python fetch.py --astana --rio"
    df = (
        pd.read_csv("rio_labels.csv")
        .set_index(["match", "map", "player", "side"])
        .sort_index()
    )
    cfg = load_model()
    v2 = json.loads(Path("second.json").read_text())
    full = prediction(cfg)

    @lru_cache(maxsize=100000)
    def neutral(s):
        return sum(full((level, *s[1:])) for level in MAPS) / len(MAPS)

    counts, make = empirical(train, neutral)
    from itertools import product

    tiers = [700, 2200, 4500]
    table = []
    for level, t, c, b, i, j in product(
        MAPS, range(1, 6), range(1, 6), range(2), range(3), range(3)
    ):
        s = (level, t, c, b, tiers[i], tiers[j])
        sample = counts[cell(s)]
        n = sum(sample.values())
        table.append(
            [level, t, c, b, i, j, n, sample[1], sample[1] / n if n else None, full(s)]
        )
    pd.DataFrame(
        table,
        columns=["map", "t", "ct", "plant", "t_buy", "ct_buy", "rounds", "t_wins", "observed", "fitted"],
    ).to_csv("probabilities.csv", index=False, float_format="%.8f", lineterminator="\n")
    funcs = {
        "model": full,
        "neutral": neutral,
        "pooled": make(None),
        "local": make(5),
        "shrunk": make(100),
    }
    out = {}
    pmap = []
    for level in MAPS:
        pre = (level, 5, 5, 0, 4500, 4500)
        after = (level, 5, 4, 0, 4500, 4500)
        row = {"map": level}
        for tag, s in [("before", pre), ("after", after)]:
            c = counts[cell(s)]
            row[tag + "_n"] = sum(c.values())
            row[tag + "_wins"] = c[1]
            row[tag + "_p"] = full(s)
        row["delta_pp"] = 100 * (full(after) - full(pre))
        pmap.append(row)
    starts = pd.DataFrame(pmap)
    print(starts.round(4).to_string(index=False))
    starts.to_csv("openings.csv", index=False, float_format="%.6f", lineterminator="\n")
    for (m, l), rs in test.items():
        result = analyze(l, rs, cfg)
        baseline = score(l, rs, v2)
        stats = summarize(rs)
        estimates = {name: transfer_map(l, rs, f, cfg) for name, f in funcs.items()}
        for p, splits in result.items():
            idx = m, l, p, "all"
            obs = df.loc[idx]
            row = splits["all"]
            assert obs.rounds == len(rs) and obs.kills == round(
                stats[p]["kills"] * len(rs)
            )
            out[idx] = {k: values.get(p, 0) for k, values in estimates.items()}
            out[idx].update(
                swing_v2=baseline.get(p, 0),
                rating_v2=rating(stats[p], baseline.get(p, 0), v2["rating"]),
                rating_v3=row["rating"],
                kast_v3=row["kast"],
                rating_given_swing=0.0,
            )
            assert abs(out[idx]["model"] - row["swing"]) < 1e-8
        for group in side_groups(rs):
            for p, s in summarize(group).items():
                side = "t" if s["ct"] == 0 else "ct"
                published = df.loc[(m, l, p, side), "swing"]
                out[m, l, p, "all"]["rating_given_swing"] += (
                    player_rating(s, published, cfg["rating"]) * len(group) / len(rs)
                )
    df = df.query("side=='all'")
    results = pd.DataFrame.from_dict(out, orient="index").reindex(df.index)
    df = pd.concat([df, results], axis=1)
    for k in results:
        obs = df[k.split("_")[0] if k not in funcs else "swing"]
        show(k, obs, df[k])
        print("worst", abs(df[k] - obs).max())
    for name, f in funcs.items():
        print(name, "Brier", np.mean([(f(s) - win) ** 2 for s, win in live(test)]))
    print(
        "Within .10",
        (abs(df.rating_v3 - df.rating) <= 0.1).sum(),
        "KAST",
        (abs(df.kast_v3 - df.kast) < 0.051).sum(),
        "sign",
        (np.sign(df.model) == np.sign(df.swing)).sum(),
    )
    gaps = (df.neutral - df.swing).abs() - (df.model - df.swing).abs()
    groups = gaps.groupby(level="match")
    indices = np.random.default_rng(42).integers(
        0, groups.ngroups, (10000, groups.ngroups)
    )
    means = groups.sum().values[indices].sum(axis=1) / groups.size().values[
        indices
    ].sum(axis=1)
    print(
        "Map improvement, 2.5/97.5 percentiles",
        np.quantile(means, [0.025, 0.975]),
        "series improved",
        sum(groups.mean() > 0),
    )
    df.to_csv("rio.csv", float_format="%.6f", lineterminator="\n")


if __name__ == "__main__":
    main()
