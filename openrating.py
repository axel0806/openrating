"""Score each side separately, then average the two ratings by rounds played."""

import json
from collections import defaultdict
from pathlib import Path

import pandas as pd
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits

from performance import summarize
from replay import load_all
from second import compile_transfers, fit, score, sides

TRAIN_IDS = set(range(2394971, 2395003)) | set(range(2394116, 2394157))
RIO_IDS = set(range(2393081, 2393089)) | set(range(2393224, 2393246))


def side_groups(rounds):
    groups = defaultdict(list)
    for r in rounds:
        groups[tuple(sorted(r["teams"]["t"]))].append(r)
    return groups.values()


def design(stats, swing):
    row = dict(stats)
    row["swing"] = swing / 10
    for key in [
        "kills",
        "deaths",
        "kast",
        "swing",
        "multi",
        "damage",
        "save",
        "kill_edge",
        "death_edge",
    ]:
        x = row.get(key, 0)
        row[key + "_ct"] = x * row["ct"]
        if key != "swing":
            row[key + "_sq"] = x * x
    for knot in (-6, 0, 6, 15):
        row[f"above_{knot}"] = max(0, (swing - knot) / 10)
    return row


def fit_rating(games, truth):
    values = {}
    for (m, level), rs in games.items():
        for group in side_groups(rs):
            for p, row in summarize(group).items():
                idx = m, level, p, "t" if p in group[0]["teams"]["t"] else "ct"
                values[idx] = design(row, truth.loc[idx, "swing"])
    assert set(values) == set(truth.index)
    x = pd.DataFrame.from_dict(values, orient="index").reindex(truth.index).fillna(0.0)
    model = Ridge(alpha=0.3).fit(x, truth.rating, sample_weight=truth.rounds / 10)
    return {"intercept": model.intercept_, **dict(zip(x.columns, model.coef_))}


def player_rating(row, swing, weights):
    return weights["intercept"] + sum(
        weights.get(k, 0) * v for k, v in design(row, swing).items()
    )


def analyze(level, rounds, cfg):
    result = defaultdict(dict)
    for group in side_groups(rounds):
        swing = score(level, group, cfg)
        for p, row in summarize(group).items():
            side = "t" if p in group[0]["teams"]["t"] else "ct"
            s = swing.get(p, 0)
            result[p][side] = {
                "swing": s,
                "rating": player_rating(row, s, cfg["rating"]),
                "kast": 100 * row["kast"],
                "rounds": len(group),
            }
    for p, splits in result.items():
        splits["all"] = {
            k: sum(v[k] * v["rounds"] for v in splits.values()) / len(rounds)
            for k in ("swing", "rating", "kast")
        }
        splits["all"]["rounds"] = len(rounds)
    return result


def load_model():
    return json.loads(Path(__file__).with_name("openrating.json").read_text())


def train():
    games = load_all(matches=TRAIN_IDS)
    truth = sides()
    assert len(games) == 179 and len(truth) == 3580, (
        "Run python fetch.py --astana first"
    )
    cfg = None
    for _ in range(3):
        data = compile_transfers(games, truth, prior=cfg)
        cfg = fit(data, truth)
        cfg["window"] = 6
    cfg["rating"] = fit_rating(games, truth)
    print(cfg["shares"])
    Path("openrating.json").write_text(json.dumps(cfg, indent=2) + "\n")


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        train()
