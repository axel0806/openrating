"""Audit maps whose ten published Swing numbers do not add up to zero."""

import json
from pathlib import Path

import pandas as pd

from replay import load_all
from study import labels, run
from swing import probability, states


def main():
    truth = labels().swing
    games = {k: v for k, v in load_all().items() if 2394971 <= k[0] <= 2395002}
    config = json.loads(Path("model.json").read_text())
    f = probability(config["weights"])
    counts = {}
    for key, rs in games.items():
        counts[key] = sum(
            bool(e and e.get("friendly")) for r in rs for _, e, _ in states(key[1], r)
        )
    df = truth.groupby(level=[0, 1]).sum().to_frame("published_sum")
    df["friendly_deaths"] = pd.Series(counts)
    for name, share in [("none", None), ("attacker", 1), ("victim", 0), ("equal", 0.5)]:
        pred = run(games, f, **config["shares"], friendly_share=share).reindex(
            truth.index
        )
        if name == "equal":
            df["model_sum"] = pred.groupby(level=[0, 1]).sum()

        error = (pred - truth).abs()

        print(name, "MAE", error.mean())
    discrepant = df.published_sum.abs() > 0.030001
    print(pd.crosstab(discrepant, df.friendly_deaths > 0))
    print("Net predicted vs published across maps", df.published_sum.corr(df.model_sum))
    df.to_csv("balance.csv", float_format="%.6f", lineterminator="\n")


if __name__ == "__main__":
    main()
