"""Infer initial T probabilities without assigning any individual kill credit."""

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from openrating import RIO_IDS, TRAIN_IDS, side_groups
from replay import load_all
from swing import MAPS


def build(games, labels):
    design = []
    target = []
    for (m, l), rs in games.items():
        for group in side_groups(rs):
            if any(
                not e["killer"] and e["tick"] <= r["end"]
                for r in group
                for e in r["events"]
            ):
                continue
            roster = group[0]["teams"]["t"]
            total = sum(labels.loc[(m, l, p, "t"), "swing"] for p in roster)
            target.append(
                sum(r["winner"] == "t" for r in group) - total * len(group) / 100
            )
            row = np.zeros((len(MAPS), 3, 3))
            for r in group:

                def tier(side, r=r):
                    value = sum(r["teams"][side].values())
                    return int(value >= 5000) + int(value >= 16450)

                row[MAPS.index(l), tier("t"), tier("ct")] += 1
            design.append(row)
    return np.array(design).reshape(-1, len(MAPS) * 9), np.array(target)


def infer(x, y):
    # Regularize rare cells toward coarse buy-pair frequencies.
    start = np.tile([0.5, 0.5, 0.05, 0.5, 0.5, 0.25, 0.95, 0.75, 0.5], len(MAPS))

    def fun(p):
        return np.r_[x @ p - y, 0.12 * (p - start)]

    return least_squares(fun, start, bounds=(0, 1), loss="soft_l1", f_scale=0.004).x


def main():
    def read(path):
        return pd.read_csv(path).set_index(["match", "map", "player", "side"])

    x, y = build(load_all(matches=TRAIN_IDS), read("observations.csv"))
    test, target = build(load_all(matches=RIO_IDS), read("rio_labels.csv"))
    p = infer(x, y)
    df = pd.DataFrame(
        p.reshape(-1, 9),
        index=MAPS,
        columns=[
            a + "_" + b for a in ("low", "mid", "high") for b in ("low", "mid", "high")
        ],
    )
    print(df.round(4))
    print("counts", x.sum(axis=0).reshape(-1, 9))
    for a, b in [(x, y), (test, target)]:
        diff = abs(a @ p - b)
        print(
            len(b),
            np.quantile(diff, [0.25, 0.5, 0.75, 0.9, 0.95, 1]),
            (diff < 0.003).mean(),
        )
    support = x.sum(axis=0).reshape(-1, 9)[:, 8]
    df["rounds_full"] = support
    df[["rounds_full", "high_high"]].rename(
        columns={"high_high": "implied_T_win"}
    ).to_csv("implied.csv", index_label="map", float_format="%.6f", lineterminator="\n")
    return df


if __name__ == "__main__":
    main()
