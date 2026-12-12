"""Audit the new estimates, fitting the failed trade coefficients on development series only."""

from collections import Counter

import numpy as np
import pandas as pd
from sklearn.metrics import r2_score

from clock_audit import labels
from fourth import analyze, ledger
from openrating import RIO_IDS, TRAIN_IDS, load_model, side_groups
from replay import load_all
from rio import cell, live
from second import prediction


def fit_refund(games, truth, cfg):
    x, y = [], []
    predict = prediction(cfg)
    for (m, level), rounds in games.items():
        if m not in TRAIN_IDS:
            continue
        for group in side_groups(rounds):
            total = []
            for fail in [(0, 0), (1, 0), (0, 1)]:
                net = Counter()
                for r in group:
                    net.update(ledger(level, r, predict, cfg, fail=fail))
                total.append(net)
            for s, team in group[0]["teams"].items():
                for p in team:
                    n = len(group)
                    baseline = total[0][p]
                    x.append([(net[p] - baseline) / np.sqrt(n) for net in total[1:]])
                    y.append(
                        (truth.loc[(m, level, p, s), "swing"] * n / 100 - baseline)
                        / np.sqrt(n)
                    )
    if len(y) != 3580:
        raise ValueError("Missing development matches")
    return np.linalg.lstsq(x, y, rcond=None)[0]


def bootstrap(df, n=20000):
    """Sample entire series together. Both variants see identical draws."""
    y = df.swing
    err = y - df.swing_v4
    stats = pd.DataFrame(
        {
            "size": 1,
            "sy": y,
            "ss": y * y,
            "se": err**2,
            "ae": abs(err),
            "gain": abs(y - df.no_refund) - abs(err),
        }
    )
    stats = stats.groupby(df.match).sum().to_numpy()
    idx = np.random.default_rng(42).integers(len(stats), size=(n, len(stats)))
    count, sy, ss, se, ae, gain = stats[idx].sum(axis=1).T
    return np.quantile(
        [1 - se / (ss - sy**2 / count), ae / count, gain / count],
        [0.005, 0.995],
        axis=1,
    )


def report(df):
    for target, metric in [
        ("swing", "model"),
        ("swing", "before_refit"),
        ("swing", "no_refund"),
        ("swing", "swing_v4"),
        ("rating", "rating_v4"),
        ("kast", "kast_v4"),
    ]:
        diff = abs(df[target] - df[metric])
        print(
            metric,
            "MAE, p90, RMSE, R2",
            diff.mean(),
            diff.quantile(0.9),
            np.sqrt((diff**2).mean()),
            r2_score(df[target], df[metric]),
        )
    err = abs(df.swing - df.swing_v4)
    print("Swing within .005, .5, 1, 2 pp", [sum(err <= k) for k in [0.005, 0.5, 1, 2]])
    print("Rating within 0.1", sum(abs(df.rating - df.rating_v4) <= 0.1))
    print(
        "MAE reduction vs no refund", abs(df.swing - df.no_refund).mean() - err.mean()
    )
    print("99% intervals for R2, MAE, MAE reduction vs no refund", bootstrap(df))


def main():
    cfg = load_model()
    games = load_all(matches=TRAIN_IDS | RIO_IDS)
    coverage = Counter(cell(s) for s, _ in live(games))
    print(
        "Unseen cells",
        3150 - len(coverage),
        "single observations",
        sum(v == 1 for v in coverage.values()),
    )
    print("Development fit, first and second loss", fit_refund(games, labels(), cfg))
    rows = []
    for (match, level), rounds in games.items():
        if match not in RIO_IDS:
            continue
        full = analyze(level, rounds, cfg)
        initial = analyze(level, rounds, cfg, adjusted=False)
        base = analyze(level, rounds, cfg, fail=(0, 0))
        for p, values in full.items():
            row = values["all"]
            rows.append(
                [
                    match,
                    level,
                    p,
                    initial[p]["all"]["swing"],
                    base[p]["all"]["swing"],
                    row["swing"],
                    row["rating"],
                    row["kast"],
                    row["min_kast"],
                    row["max_kast"],
                ]
            )
    keys = ["match", "map", "player"]
    result = pd.DataFrame(
        rows,
        columns=keys
        + [
            "before_refit",
            "no_refund",
            "swing_v4",
            "rating_v4",
            "kast_v4",
            "low",
            "high",
        ],
    )
    original = pd.read_csv("rio.csv")[
        keys + ["rounds", "swing", "rating", "kast", "model", "url"]
    ]
    df = original.merge(result, on=keys, validate="1:1")
    if len(df) != 700:
        raise ValueError("Missing Rio scores")
    report(df)
    df.to_csv("fourth.csv", index=False, float_format="%.8f", lineterminator="\n")


if __name__ == "__main__":
    main()
