"""Reproduce the Cologne experiment. Run after fetching the replay tables."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from calibrate import refine
from rating import estimate, map_stats
from replay import load_all
from swing import probability, score_map, train


def labels():
    df = pd.read_csv("cologne.csv")
    df.player = df.player.replace({"techno": "techno4k"})
    df = df.set_index(["match", "map", "player"]).sort_index()
    assert df.index.is_unique and len(df) == 830
    return df


def run(games, predict, **options):
    scores = {}
    for (match, level), rs in games.items():
        scores.update(
            {
                (match, level, p): score
                for p, score in score_map(level, rs, predict, **options).items()
            }
        )
    return pd.Series(scores)


def metrics(obs, est):
    error = np.asarray(est) - np.asarray(obs)
    if not np.isfinite(error).all():
        raise ValueError("Incomplete scores")
    return {
        "mae": np.mean(abs(error)),
        "rmse": np.sqrt(np.mean(error**2)),
        "r2": 1 - np.sum(error**2) / np.sum((obs - obs.mean()) ** 2),
        "corr": np.corrcoef(obs, est)[0, 1],
        "p90": np.quantile(abs(error), 0.9),
    }


def show(tag, obs, est):
    print(tag, {k: round(float(v), 4) for k, v in metrics(obs, est).items()})


def main():
    data = load_all()
    training = {k: v for k, v in data.items() if 2394971 <= k[0] < 2394996}
    hold = {k: v for k, v in data.items() if 2394996 <= k[0] <= 2395002}
    assert len(training) == 64 and len(hold) == 19, "Run python fetch.py first"
    truth = labels()
    train_y = truth.query("match < 2394996").swing
    test = truth.query("match >= 2394996").copy()
    replay = pd.DataFrame.from_dict(
        {
            (*key, p): s
            for key, rs in (training | hold).items()
            for p, s in map_stats(rs).items()
        },
        orient="index",
    )
    replay.index.names = truth.index.names
    replay = replay.reindex(truth.index)
    assert (truth.kills == replay.kills).all()
    print(
        "Round counts", sum(map(len, training.values())), sum(map(len, hold.values()))
    )
    print(
        "Alignment MAE",
        (
            truth[["kills", "deaths", "kast", "adr"]]
            - replay[["kills", "deaths", "kast", "adr"]]
        )
        .abs()
        .mean(),
    )
    # Choose the trade window using development data only.
    inner = {k: v for k, v in training.items() if k[0] < 2394991}
    validation = {k: v for k, v in training.items() if k[0] >= 2394991}
    for window in (3, 4, 5, 6, 7, 9):
        w, o = refine(
            inner, train_y[train_y.index.get_level_values(0) < 2394991], window=window
        )
        obs = train_y[train_y.index.get_level_values(0) >= 2394991]
        show(
            f"validation {window}s",
            obs,
            run(validation, probability(w), **o).reindex(obs.index),
        )
    weights, opts = refine(training, train_y, window=5)
    config = {"weights": list(weights), "shares": opts}
    print(config)
    Path("model.json").write_text(json.dumps(config, indent=2) + "\n")
    f = probability(weights)
    test["predicted"] = run(hold, f, **opts)
    show("Swing", test.swing, test.predicted)
    for label, params in [
        ("no credit split", {"trade_damage": 0, "damage": 0, "flash": 0, "trade": 0}),
        ("no friendly debit", {"friendly_share": None}),
        ("no closing credit", {"terminal": False}),
        ("no trade", {"trade": 0, "trade_damage": opts["damage"]}),
        ("no flash", {"flash": 0}),
        ("no damage", {"trade_damage": 0, "damage": 0}),
        ("plant transfer", {"plant_share": 1}),
    ]:
        show(label, test.swing, run(hold, f, **(opts | params)).reindex(test.index))
    show(
        "outcome-only probability",
        test.swing,
        run(hold, probability(train(training)), **opts).reindex(test.index),
    )
    neutral = lambda s: f((*s[:4], 4500, 4500))
    show("no economy", test.swing, run(hold, neutral, **opts).reindex(test.index))
    test["rating_proxy"] = [
        estimate(replay.loc[i], val) for i, val in test.predicted.items()
    ]
    test["without_swing"] = [estimate(replay.loc[i]) for i in test.index]
    show("Replay rating", test.rating, test.rating_proxy)
    show("Replay without swing", test.rating, test.without_swing)
    for idx, group in test.groupby(level=0):
        show(f"Swing match {idx}", group.swing, group.predicted)
    print("Worst swing miss", float((test.swing - test.predicted).abs().max()))
    print("Worst rating miss", float((test.rating - test.rating_proxy).abs().max()))
    test.to_csv("playoffs.csv", float_format="%.6f", lineterminator="\n")


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
