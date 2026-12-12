"""Replay features for a player-map rating and a reconstruction of scoreboard KAST."""

from collections import Counter

from sklearn.linear_model import Ridge

from second import trade_event


def round_stats(r, window=5.5):
    members = {p: s for s in r["teams"] for p in r["teams"][s]}
    items = {p: v for team in r["teams"].values() for p, v in team.items()}
    counters = {p: Counter() for p in members}
    past = []
    for e in r["events"]:
        v = e["victim"]
        counters[v]["deaths"] = 1
        a = e["killer"]
        if not a:
            continue
        counters[a]["kills"] += 1

        # Coarse equipment advantage. Values are capped to limit the influence of utility.
        def value(p):
            return min(items[p], 5000) / 5000

        diff = value(a) - value(v)
        counters[a]["kill_edge"] += diff
        counters[v]["death_edge"] -= diff
        counters[a]["own_value"] += value(a)
        counters[v]["lost_value"] += value(v)
        counters[a]["late"] += int(e["tick"] > r["end"])
        if e["flash"]:
            counters[e["flash"]]["flash"] += 1
        if e["assist"] in members:
            counters[e["assist"]]["assists"] += 1
        traded = trade_event(e, past, window)
        if traded:
            counters[traded["victim"]]["traded"] = 1
        past.append(e)
    for p, s in members.items():
        stats = counters[p]
        stats["kast"] = int(
            not stats["deaths"]
            or bool(stats["kills"] or stats["assists"] or stats["traded"])
        )
        stats["save"] = int(not stats["deaths"] and r["winner"] != s)
        stats["won"] = int(r["winner"] == s)
        stats["ct"] = int(s == "ct")
        stats["damage"] = r["dealt"].get(p, 0) / 100
        stats["multi"] = max(0, stats["kills"] - 1)
        stats["triple"] = max(0, stats["kills"] - 2)
        stats["clean"] = int(not stats["deaths"] and not stats["kills"])
    return counters


def summarize(rounds):
    total = {}
    for r in rounds:
        for p, row in round_stats(r).items():
            total.setdefault(p, Counter()).update(row)
    return {
        p: Counter({name: v / len(rounds) for name, v in row.items()})
        for p, row in total.items()
    }


def train_rating(games, truth, alpha=0.3):
    from pandas import DataFrame

    values = {
        (*k, p): dict(stats)
        for k, rs in games.items()
        for p, stats in summarize(rs).items()
    }
    x = DataFrame.from_dict(values, orient="index").reindex(truth.index).fillna(0.0)
    x["swing"] = truth.swing.values
    model = Ridge(alpha=alpha).fit(x, truth.rating)
    return dict(intercept=float(model.intercept_), **dict(zip(x.columns, model.coef_)))


def rating(row, swing, weights):
    return (
        sum(
            v * row.get(k, 0)
            for k, v in weights.items()
            if k not in ("intercept", "swing")
        )
        + weights["intercept"]
        + weights["swing"] * swing
    )
