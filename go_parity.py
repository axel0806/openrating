"""Compare the released Go scorer with the Python reference on identical events."""

import argparse
import json
import os
import subprocess
import tempfile
from itertools import product
from pathlib import Path

from fourth import analyze
from openrating import RIO_IDS, TRAIN_IDS, load_model
from replay import load_all
from second import prediction
from test_openrating import example


def sample_games():
    first = example()
    e = first["events"][0]
    first["events"].extend(
        [
            dict(e, tick=220, victim="g"),
            dict(
                e,
                tick=472,
                killer="h",
                victim="a",
                damage={"h": 85, "i": 15},
                flash="j",
            ),
            dict(e, tick=3072, killer="i", victim="b", damage={"i": 100}),
        ]
    )
    second = example()
    second["teams"] = {"t": first["teams"]["ct"], "ct": first["teams"]["t"]}
    second["winner"] = "ct"
    second["defuser"] = "c"
    yield "mirage", [first, second]
    yield "unknown", [first, second]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--archive", action="store_true", help="Include all 249 cached maps"
    )
    parser.add_argument(
        "--refresh", action="store_true", help="Regenerate shared odds for unseen maps"
    )
    args = parser.parse_args()
    cfg = load_model()
    f = prediction(cfg)
    tiers = (700, 2200, 4500)
    cells = product(range(1, 6), range(1, 6), range(2), tiers, tiers)
    neutral = [f(("", *k)) for k in cells]
    path = Path("neutral.json")
    if args.refresh:
        path.write_text(json.dumps(neutral) + "\n")
    if any(
        abs(a - b) > 1e-12
        for a, b in zip(neutral, json.loads(path.read_text()), strict=True)
    ):
        raise ValueError("Regenerate neutral.json using --refresh")
    games = list(sample_games())
    if args.archive:
        archive = load_all(matches=TRAIN_IDS | RIO_IDS)
        if len(archive) != 249:
            raise ValueError("Missing replay tables")
        games.extend((level, rs) for (_, level), rs in archive.items())
    with tempfile.TemporaryDirectory() as tmp:
        fixture = Path(tmp) / "scores.jsonl"
        with fixture.open("w", encoding="utf-8") as file:
            for level, rs in games:
                expected = analyze(level, rs, cfg)
                print(
                    json.dumps({"level": level, "rounds": rs, "expected": expected}),
                    file=file,
                )
        subprocess.run(
            ["go", "test", "-count=1", "-v", "."],
            check=True,
            env={**os.environ, "OPENRATING_FIXTURES": str(fixture)},
        )


if __name__ == "__main__":
    main()
