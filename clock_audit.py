"""Audit KAST predictions and test whole-second timing consistency separately."""

import numpy as np
import pandas as pd

from kast import counts, summary
from openrating import RIO_IDS, TRAIN_IDS, side_groups
from performance import summarize
from replay import load_all


def labels():
    return (
        pd.concat([pd.read_csv(x) for x in ("observations.csv", "rio_labels.csv")])
        .set_index(["match", "map", "player", "side"])
        .sort_index()
    )


def main():
    truth = labels()
    games = load_all(matches=TRAIN_IDS | RIO_IDS)
    rows = []
    maps = []
    for (m, l), rs in games.items():
        by_side = []
        for group in side_groups(rs):
            for p, values in counts(group).items():
                s = "t" if p in group[0]["teams"]["t"] else "ct"
                actual = round(truth.loc[(m, l, p, s), "kast"] * len(group) / 100)
                by_side.append(values == actual)
        valid = np.stack(by_side).all(axis=0)
        maps.append([m, l, int(valid.sum())])
        old = summarize(rs)
        for p, vs in counts(rs).items():
            actual = truth.loc[(m, l, p, "all"), "kast"]
            n = len(rs)
            pred = summary(vs, n)
            rows.append(
                [
                    m,
                    l,
                    p,
                    n,
                    actual,
                    100 * old[p]["kast"],
                    pred["kast"],
                    pred["min_kast"],
                    pred["max_kast"],
                ]
            )
    out = pd.DataFrame(
        rows, columns=["match", "map", "player", "rounds", "published", "v3", "estimated", "low", "high"]
    )
    clocks = pd.DataFrame(maps, columns=["match", "map", "consistent_phases"])
    print("Consistent maps", sum(clocks.consistent_phases > 0), "of", len(clocks))
    print("Number of possible phases", clocks.consistent_phases.describe())
    for name, d in [("all", out), ("Rio", out[out.match.isin(RIO_IDS)])]:
        for tag in ["v3", "estimated"]:
            diff = (d[tag] * d.rounds / 100).round() - (
                d.published * d.rounds / 100
            ).round()
            print(
                name,
                tag,
                "exact",
                sum(diff == 0),
                "of",
                len(d),
                "absolute count difference",
                diff.abs().sum(),
                "MAE",
                abs(d[tag] - d.published).mean(),
            )
        print(
            "outside range",
            sum((d.low > d.published + 0.051) | (d.high < d.published - 0.051)),
        )
    out.to_csv("kast_audit.csv", index=False, float_format="%.6f", lineterminator="\n")
    clocks.to_csv("clock_counts.csv", index=False, lineterminator="\n")


if __name__ == "__main__":
    main()
