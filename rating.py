"""Apply the earlier six-variable regression to replay-derived inputs."""

from collections import Counter


def map_stats(rounds):
    total = {}
    for r in rounds:
        kills = Counter(e["killer"] for e in r["events"] if e["killer"])
        dead = {e["victim"] for e in r["events"]}
        kast = set(kills)
        for i, e in enumerate(r["events"]):
            if not e["killer"]:
                continue
            if e["flash"]:
                kast.add(e["flash"])
            kast.update(a for a, d in e["damage"].items() if d >= 40)
            for k in reversed(r["events"][:i]):
                if e["tick"] - k["tick"] > 320:
                    break
                if k["killer"] == e["victim"]:
                    kast.add(k["victim"])
                    break
        for side in r["teams"].values():
            for p in side:
                total.setdefault(p, Counter()).update(
                    {
                        "kills": kills[p],
                        "deaths": int(p in dead),
                        "kast": int(p not in dead or p in kast),
                        "mk": int(kills[p] >= 2),
                        "damage": r["dealt"].get(p, 0),
                    }
                )
    return {
        p: {
            "kills": x["kills"],
            "deaths": x["deaths"],
            "adr": x["damage"] / len(rounds),
            "kast": x["kast"] * 100 / len(rounds),
            "mk": x["mk"],
            "rounds": len(rounds),
        }
        for p, x in total.items()
    }


def estimate(s, swing=None):
    k, d, m = [s[name] / s["rounds"] for name in ["kills", "deaths", "mk"]]
    if swing is None:
        return (
            0.3146165
            + 0.6174906 * k
            - 0.6318487 * d
            + 0.006454 * s["adr"]
            + 0.0036172 * s["kast"]
            + 0.3056574 * m
        )
    return (
        0.4356464
        + 0.4310387 * k
        - 0.1634303 * d
        + 0.00394 * s["adr"]
        + 0.0023235 * s["kast"]
        + 0.0972438 * m
        + 0.0416106 * swing
    )
