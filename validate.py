"""Fit only on Cologne, then score all maps in Astana without refitting."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from performance import rating, summarize, train_rating
from rating import estimate, map_stats
from replay import load_all
from second import BASE, SHARES, compile_transfers, fast, fit, score, training
from study import show
from swing import probability, score_map


def totals():
    return (
        pd.read_csv("observations.csv")
        .query('side=="all"')
        .set_index(["match", "map", "player"])
        .sort_index()
    )


def compare_rules(games, d):
    results = []
    for order, window in [
        ("last", 5),
        ("last", 6),
        ("first", 4),
        ("first", 5),
        ("first", 5.5),
        ("first", 6),
        ("first", 6.5),
        ("first", 7),
    ]:
        data = compile_transfers(games, d, window, order)
        cases = {"fitted": {}}
        if order == "first" and window == 6:
            plant = {k: 0 for k in SHARES if "_" in k and k != "trade_damage"}
            cases.update(
                {
                    "equal plant": plant,
                    "living plant": dict(plant, t_alive=1, ct_alive=1),
                    "no flash": {"flash": 0},
                    "prior gain and loss": dict(plant, t_credit=1, ct_cost=1),
                }
            )
        for tag, fixed in cases.items():
            error = d.swing.copy()
            for fold in range(5):
                mask = d.index.get_level_values(0) % 5 != fold
                cfg = fit(data, d, mask=mask, fixed=fixed)
                error[~mask] = fast(data, cfg, d)[~mask] - d.swing[~mask]
            grouped = (error * d.rounds).groupby(
                level=[0, 1, 2]
            ).sum() / d.rounds.groupby(level=[0, 1, 2]).sum()
            results.append(
                {
                    "order": order,
                    "window": window,
                    "rule": tag,
                    "side_rmse": np.mean(error**2) ** 0.5,
                    "map_rmse": np.mean(grouped**2) ** 0.5,
                    "map_mae": grouped.abs().mean(),
                }
            )
            print(results[-1], flush=True)
    pd.DataFrame(results).to_csv(
        "rules.csv", index=False, float_format="%.6f", lineterminator="\n"
    )


def train():
    games, d = training()
    assert len(games) == 83
    cfg = None
    for _ in range(3):
        data = compile_transfers(games, d, prior=cfg)
        cfg = fit(data, d)
        cfg["window"] = 6
    cfg["rating"] = train_rating(games, totals().query("match>=2394971"))
    print(cfg["shares"], cfg["rating"])
    Path("second.json").write_text(json.dumps(cfg, indent=2) + "\n")
    return cfg


def evaluate(cfg):
    games = {k: v for k, v in load_all().items() if 2394116 <= k[0] <= 2394156}
    truth = totals().query("match<=2394156")
    assert len(games) == 96 and len(truth) == 960, "Run python fetch.py --astana"
    print(len(games), "maps", sum(map(len, games.values())), "rounds")
    baseline = probability(BASE["weights"])
    out = {}
    for k, rs in games.items():
        first = score_map(k[1], rs, baseline, **BASE["shares"])
        new = score(k[1], rs, cfg)
        basic = map_stats(rs)
        rows = summarize(rs)
        for p, row in rows.items():
            idx = (*k, p)
            original = truth.loc[idx]
            assert original.kills == basic[p]["kills"] and original.rounds == len(rs)
            swing = new.get(p, 0)
            out[idx] = {
                "swing_v1": first.get(p, 0),
                "swing_v2": swing,
                "kast_v1": basic[p]["kast"],
                "kast_v2": row["kast"] * 100,
                "rating_v1": estimate(basic[p], first.get(p, 0)),
                "rating_v2": rating(row, swing, cfg["rating"]),
                "rating_given_swing": rating(row, original.swing, cfg["rating"]),
            }
    results = pd.DataFrame.from_dict(out, orient="index").reindex(truth.index)
    df = pd.concat([truth, results], axis=1)
    for k in results:
        obs = df[k.split("_")[0]]
        show(k, obs, df[k])
        print("worst", abs(df[k] - obs).max())
    print("Within 0.1", (abs(df.rating_v2 - df.rating) <= 0.1).sum())
    print("KAST exact", (abs(df.kast_v2 - df.kast) < 0.051).sum())
    print("Sign", (np.sign(df.swing_v2) == np.sign(df.swing)).sum())
    df.to_csv("astana.csv", float_format="%.6f", lineterminator="\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--rules", action="store_true")
    cli.add_argument("--train", action="store_true")
    cli.add_argument("--evaluate", action="store_true")
    args = cli.parse_args()
    with threadpool_limits(limits=1):
        if args.rules:
            compare_rules(*training())
        if args.train:
            train()
        if args.evaluate:
            evaluate(json.loads(Path("second.json").read_text()))
        if not any(vars(args).values()):
            cli.print_help()
