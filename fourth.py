"""Event transfers with separate successful and failed trade adjustments."""

import csv
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

from kast import HZ, counts, summary
from openrating import player_rating, side_groups
from performance import summarize
from rio import cell
from second import prediction
from swing import closing_shares, normalize, states

FAIL = (0.24, 0.08)


def overlap(previous, tick):
    """Fraction of the whole-second clock phases that allow a trade."""
    return min(1.0, max(0.0, 6 - (tick - previous) / HZ))


def split(e, recent):
    killer = e["killer"]
    give = Counter({killer: 1.0})
    trades = [
        (other["victim"], q) for other, _, q in recent if other["killer"] == e["victim"]
    ]
    q = 0.0
    if trades:
        target, q = trades[-1]
        give[killer] -= 0.4 * q
        give[target] += 0.4 * q
        if len(trades) > 1:
            earlier, chance = trades[0]
            give[target] -= 0.2 * chance
            give[earlier] += 0.2 * chance
    if e["flash"]:
        give[killer] -= 0.1
        give[e["flash"]] += 0.1
    for p, share in normalize(e["damage"]).items():
        amount = share * (0.60 * (1 - q) + 0.36 * q)
        give[p] += amount
        give[killer] -= amount
    return give


def ledger(level, r, predict, cfg, trace=None, *, fail=FAIL):
    side = {p: s for s in r["teams"] for p in r["teams"][s]}
    winners = set(r["teams"][r["winner"]])
    paid, cost, net = Counter(), Counter(), Counter()
    past = []
    clutch = {}
    before = None

    def book(tick, label, changes):
        net.update(changes)
        if trace is not None:
            trace.append(
                (
                    tick,
                    before,
                    after,
                    label,
                    {p: 100 * v for p, v in changes.items() if v},
                )
            )

    for state, e, alive in states(level, r):
        if len(winners & alive) == 1 and alive - winners:
            clutch = {next(iter(winners & alive)): 1}
        after = predict(state)
        if before is None:
            before = after
            continue
        change = Counter()
        if e is None:
            for team, sign, pool in [("t", 1, paid), ("ct", -1, cost)]:
                members = r["teams"][team]
                shares = normalize(
                    {p: max(0, pool[p]) for p in members}
                ) or dict.fromkeys(members, 1 / len(members))
                for p, w in shares.items():
                    change[p] += sign * w * (after - before)
            book(r["plant"], "Plant", change)
            paid.clear()
        else:
            a, b = e["killer"], e["victim"]
            delta = max(0, (after - before) * (1 if side[b] == "ct" else -1))
            if a:
                recent = [
                    (k, d, q)
                    for k, d in past
                    if (q := overlap(k["tick"], e["tick"])) > 0
                ]
                for p, w in split(e, recent).items():
                    change[p] += delta * w
                    paid[p] += delta * w
                change[b] -= delta
                cost[b] += delta
                label = f"{a} -> {b}"
                for k, loss, q in reversed(recent):
                    if k["killer"] == a:
                        refund = q * (fail[0] * loss + fail[1] * delta)
                        change[k["victim"]] += refund
                        change[b] -= refund
                        label += (
                            f" (failed trade, {100 * refund:.2f} pp to {k['victim']})"
                        )
                        break
                past.append((e, delta))
                book(e["tick"], label, change)
            elif e.get("friendly"):
                tk = cfg["shares"]["tk"]
                change[e["friendly"]] -= tk * delta
                change[b] -= (1 - tk) * delta
                book(e["tick"], f"{e['friendly']} -> {b} (friendly)", change)
        before = after
    losers = alive - winners
    if losers:
        after = float(r["winner"] == "t")
        residual = abs(after - before)
        change = Counter(
            {p: w * residual for p, w in closing_shares(r, alive, paid, clutch).items()}
        )
        change.update({p: -residual / len(losers) for p in losers})
        book(r["end"], "Round settlement", change)
    return net


@lru_cache(maxsize=1)
def table():
    with Path(__file__).with_name("refined.csv").open(encoding="utf-8") as file:
        return {
            (
                row["map"],
                *[int(row[k]) for k in ("t", "ct", "plant", "t_buy", "ct_buy")],
            ): float(row["refined"])
            for row in csv.DictReader(file)
        }


def refined_prediction(cfg):
    odds = table()
    default = prediction(cfg)

    def predict(s):
        key = cell(s)
        return odds[key] if key in odds else default(s)

    return predict


def analyze(level, rounds, cfg, *, fail=FAIL, adjusted=True):
    result = defaultdict(dict)
    predict = refined_prediction(cfg) if adjusted else prediction(cfg)
    for group in side_groups(rounds):
        total = Counter()
        for r in group:
            total.update(ledger(level, r, predict, cfg, fail=fail))
        kvals = counts(group)
        for p, row in summarize(group).items():
            side = "t" if p in group[0]["teams"]["t"] else "ct"
            s = 100 * total[p] / len(group)
            kast = summary(kvals[p], len(group))
            row["kast"] = kast["kast"] / 100
            result[p][side] = {
                "swing": s,
                "rating": player_rating(row, s, cfg["rating"]),
                "rounds": len(group),
                **kast,
            }
    for p, values in counts(rounds).items():
        splits = result[p]
        avg = {
            k: sum(row[k] * row["rounds"] for row in splits.values()) / len(rounds)
            for k in ("swing", "rating")
        }
        splits["all"] = {**avg, "rounds": len(rounds), **summary(values, len(rounds))}
    return result
