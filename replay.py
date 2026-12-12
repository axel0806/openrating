"""Convert awpy event tables to time-ordered, round-local records."""

import json
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd


def name(x):
    return str(x).strip().lower() if pd.notna(x) else ""


def read_map(path):
    def table(key, columns=None):
        return pd.read_parquet(path / (key + ".parquet"), columns=columns)

    rounds = table("rounds")
    ticks = table(
        "ticks",
        ["tick", "name", "side", "current_equip_value", "has_defuser", "health"],
    )
    # Sample the starting loadout at freeze end. Track later kit pickups too.
    times = rounds.freeze_end.to_numpy()
    roster = ticks[ticks.tick.isin(times)].copy()
    kits = ticks[(ticks.side == "ct") & (ticks.health > 0) & ticks.has_defuser]
    kit_ticks = set(kits.tick.unique().tolist())
    del ticks, kits
    kills = table("kills").sort_values("tick", kind="stable")
    damage = table("damages")
    bombs = table("bomb")
    result = []
    for r in rounds.itertuples():
        if r.winner not in ["ct", "t"] or r.end <= r.freeze_end:
            continue
        side = roster[roster.tick == r.freeze_end]
        teams = {
            s: {
                name(x.name): int(x.current_equip_value)
                for x in side[side.side == s].itertuples()
            }
            for s in ["t", "ct"]
        }
        if sorted(map(len, teams.values())) != [5, 5]:
            continue
        roster_names = set(teams["t"]) | set(teams["ct"])
        plant = int(r.bomb_plant) if pd.notna(getattr(r, "bomb_plant", None)) else None
        defuser = ""
        if len(bombs):
            for b in bombs[bombs.round_num == r.round_num].itertuples():
                if b.event == "defuse":
                    defuser = name(b.name)
        events = []
        hurts = damage[damage.round_num == r.round_num]
        dealt = Counter()
        for h in hurts.itertuples():
            if (
                h.tick >= r.freeze_end
                and h.attacker_side != h.victim_side
                and name(h.attacker_name) in roster_names
            ):
                dealt[name(h.attacker_name)] += int(h.dmg_health_real)
        for k in kills[kills.round_num == r.round_num].itertuples():
            v = name(k.victim_name)
            if k.tick < r.freeze_end or v not in roster_names:
                continue
            killer = name(k.attacker_name)
            friendly = k.attacker_side == k.victim_side or killer not in roster_names
            shares = Counter()
            for h in hurts[
                (hurts.victim_name == k.victim_name) & (hurts.tick <= k.tick)
            ].itertuples():
                a = name(h.attacker_name)
                if a in roster_names and h.attacker_side != k.victim_side:
                    shares[a] += int(h.dmg_health_real)
            flash = name(k.assister_name) if k.assistedflash else ""
            events.append(
                {
                    "tick": int(k.tick),
                    "world": k.weapon == "world",
                    "killer": "" if friendly else killer,
                    "friendly": killer
                    if friendly and killer in roster_names and k.weapon != "world"
                    else "",
                    "victim": v,
                    "damage": dict(shares),
                    "assist": name(k.assister_name) if not k.assistedflash else "",
                    "flash": flash if flash in roster_names else "",
                    "kit": (int(k.tick) - 1 in kit_ticks),
                }
            )
        result.append(
            {
                "teams": teams,
                "dealt": dict(dealt),
                "plant": plant,
                "defuser": defuser,
                "winner": r.winner,
                "end": int(r.end),
                "events": events,
            }
        )
    return result


def load_all(base=Path(".cache"), matches=None):
    records = defaultdict(list)
    for path in sorted(base.glob("[0-9]*/m*_de_*/ticks.parquet")):
        match = path.parents[1].name
        if matches is not None and int(match) not in matches:
            continue
        level = path.parent.name.split("_de_")[1]
        cache = path.with_name("events-v5.json")
        if not cache.exists():
            rounds = read_map(path.parent)
            cache.write_text(json.dumps(rounds))
        rounds = json.loads(cache.read_text())
        if any("world" not in e for r in rounds for e in r["events"]):
            # Upgrade older caches without reading the full tick table again.
            kills = pd.read_parquet(
                path.with_name("kills.parquet"),
                columns=["tick", "victim_name", "weapon"],
            )
            worlds = {
                (row.tick, name(row.victim_name))
                for row in kills.itertuples()
                if row.weapon == "world"
            }
            for r in rounds:
                for e in r["events"]:
                    e["world"] = (e["tick"], e["victim"]) in worlds
            cache.write_text(json.dumps(rounds))
        records[(int(match), level)].extend(rounds)
    return records


if __name__ == "__main__":
    data = load_all()
    print(len(data), "maps", sum(map(len, data.values())), "rounds")
    for key, rs in data.items():
        names = {p for r in rs for t in r["teams"].values() for p in t}
        if len(names) != 10 or len(rs) < 13:
            print(key, len(rs), len(names))
