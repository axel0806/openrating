"""Local command for server replays. No online requests or persistent demo copies."""

import argparse
import gzip
import tempfile
from collections import Counter, defaultdict
from contextlib import contextmanager
from pathlib import Path

import pandas as pd
import zstandard
from demoparser2 import DemoParser

from fourth import analyze, ledger, refined_prediction
from openrating import load_model


@contextmanager
def unpack(path):
    if path.suffix == ".dem":
        yield path
        return
    if path.suffix not in (".gz", ".zst"):
        raise ValueError("Expected .dem, .dem.gz or .dem.zst")
    with tempfile.TemporaryDirectory() as temp:
        dest = Path(temp) / "match.dem"
        opener = gzip.open if path.suffix == ".gz" else zstandard.open
        with opener(path, "rb") as src, dest.open("wb") as out:
            while block := src.read(1024**2):
                if out.tell() + len(block) > 3 * 1024**3:
                    raise ValueError("Replay exceeds 3 GiB")
                out.write(block)
        yield dest


def parse(path):
    parser = DemoParser(str(path))
    level = parser.parse_header()["map_name"].removeprefix("de_")
    frames = dict(
        parser.parse_events(
            [
                "player_death",
                "player_hurt",
                "round_freeze_end",
                "round_start",
                "round_officially_ended",
                "round_end",
                "round_announce_match_start",
                "bomb_planted",
                "bomb_defused",
            ],
            other=["is_warmup_period"],
        )
    )

    def events(key):
        return [
            r
            for r in frames.get(key, pd.DataFrame()).itertuples()
            if not r.is_warmup_period
        ]

    start = max((x.tick for x in events("round_announce_match_start")), default=0)
    freezes = [e.tick for e in events("round_freeze_end") if e.tick >= start]
    deaths = sorted(events("player_death"), key=lambda x: x.tick)
    ticks = freezes + [e.tick - 1 for e in deaths]
    if not freezes or not deaths:
        raise ValueError("No complete competitive rounds found")
    columns = [
        "health",
        "has_defuser",
        "current_equip_value",
        "team_num",
        "is_defusing",
    ]
    samples = parser.parse_ticks(columns, ticks=sorted(set(ticks)))
    grouped = {tick: frame for tick, frame in samples.groupby("tick")}
    rounds = []
    previous_end = -1
    for end in events("round_end"):
        if end.tick < start or end.winner not in ["CT", "T"]:
            continue
        freeze = max((t for t in freezes if previous_end < t < end.tick), default=None)
        previous_end = end.tick
        if freeze not in grouped:
            raise ValueError("Missing freeze-end roster")
        team = {
            s: {
                p.name: int(p.current_equip_value)
                for p in grouped[freeze].itertuples()
                if p.team_num == n
            }
            for n, s in [(2, "t"), (3, "ct")]
        }
        side = {p: s for s in team for p in team[s]}
        if len(side) != 10 or len(team["ct"]) != 5:
            raise ValueError(
                "Requires a 5v5 server replay with ten distinct, stable player names"
            )

        # KAST and scoreboard totals include exits. Swing stops at round_end.
        stop = min(
            (
                x.tick
                for kind in ("round_start", "round_officially_ended")
                for x in events(kind)
                if x.tick > end.tick
            ),
            default=end.tick + 321,
        )

        def inside(e, freeze=freeze, stop=stop):
            return freeze <= e.tick < stop

        plant = next((e.tick for e in events("bomb_planted") if inside(e)), None)
        defuser = next((e.user_name for e in events("bomb_defused") if inside(e)), "")
        damage = defaultdict(Counter)
        hp = Counter()
        for h in sorted(filter(inside, events("player_hurt")), key=lambda x: x.tick):
            v = h.user_name
            amount = max(0, min(h.dmg_health, 100 - hp[v]))
            hp[v] += amount
            if h.attacker_name in side and side[h.attacker_name] != side.get(v):
                damage[v][h.attacker_name] += amount
        dealt = Counter()
        for contributions in damage.values():
            dealt.update(contributions)
        kills = []
        for k in filter(inside, deaths):
            v = k.user_name
            if v not in side:
                raise ValueError("Player name changed mid-round")
            a = (
                k.attacker_name
                if k.attacker_name in side and side[k.attacker_name] != side[v]
                else ""
            )
            flash = (
                k.assister_name if k.assistedflash and k.assister_name in side else ""
            )
            state = grouped.get(k.tick - 1)
            ct = (
                []
                if state is None
                else [x for x in state.itertuples() if x.team_num == 3 and x.health > 0]
            )
            kills.append(
                {
                    "tick": k.tick,
                    "world": k.weapon == "world",
                    "killer": a,
                    "friendly": k.attacker_name
                    if not a and k.attacker_name in side and k.weapon != "world"
                    else "",
                    "victim": v,
                    "damage": dict(damage[v]),
                    "assist": k.assister_name
                    if not k.assistedflash and k.assister_name in side
                    else "",
                    "flash": flash,
                    "kit": any(x.has_defuser for x in ct),
                    "defusing": any(x.is_defusing for x in ct),
                }
            )
        rounds.append(
            {
                "teams": team,
                "dealt": dealt,
                "plant": plant,
                "defuser": defuser,
                "winner": end.winner.lower(),
                "end": end.tick,
                "events": kills,
            }
        )
    if (
        not rounds
        or len({p for r in rounds for s in r["teams"].values() for p in s}) != 10
    ):
        raise ValueError("Expected one complete map with a consistent lineup")
    return level, rounds


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--version", action="version", version="OpenRating 1.0.0")
    cli.add_argument("demo", type=Path)
    cli.add_argument(
        "--round", type=int, help="Show the probability ledger for this one-based round"
    )
    cli.add_argument(
        "--sides", action="store_true", help="Include T and CT ratings and Swing"
    )
    args = cli.parse_args()
    with unpack(args.demo) as path:
        level, rounds = parse(path)
    config = load_model()
    scores = analyze(level, rounds, config)
    print(
        f"{level} | {len(rounds)} rounds | estimated Swing in percentage points per round"
    )
    print("Player                    Swing    Rating   KAST    Range if timing matters")
    for p, splits in sorted(scores.items(), key=lambda item: -item[1]["all"]["swing"]):
        for side in ["all", "t", "ct"] if args.sides else ["all"]:
            if side not in splits:
                continue
            row = splits[side]
            label = p if side == "all" else f"  {side.upper()} ({row['rounds']} rounds)"
            interval = ""
            if row["min_kast"] != row["max_kast"]:
                interval = f"   {row['min_kast']:.1f}% to {row['max_kast']:.1f}%"
            print(
                f"{label:24} {row['swing']:+6.2f}    {row['rating']:5.2f}   {row['kast']:4.1f}%{interval}"
            )
    if args.round is not None:
        if not 1 <= args.round <= len(rounds):
            cli.error("Round out of range")
        trace = []
        totals = ledger(
            level,
            rounds[args.round - 1],
            refined_prediction(config),
            config,
            trace=trace,
        )
        print("Tick    T win chance       Event and player transfers (pp)")
        for tick, before, after, label, changes in trace:
            split = ", ".join(
                f"{p} {value:+.2f}"
                for p, value in sorted(changes.items(), key=lambda item: -item[1])
            )
            print(f"{tick:6}  {before:6.1%} -> {after:6.1%}    {label}   {split}")
        print("Net including plant and round-end transfers (pp)")
        for p, v in totals.items():
            print(f"{p:24} {100 * v:+.2f}")


if __name__ == "__main__":
    main()
