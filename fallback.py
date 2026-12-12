"""Test one map-specific or shared probability source for an entire round."""

from collections import Counter
from functools import lru_cache

import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score

from fourth import ledger, refined_prediction
from openrating import RIO_IDS, TRAIN_IDS, load_model
from replay import load_all
from rio import cell, live
from swing import MAPS, states


def main():
    cfg = load_model()
    fitted = refined_prediction(cfg)

    @lru_cache(maxsize=100000)
    def pooled(s):
        return sum(fitted((level, *s[1:])) for level in MAPS) / len(MAPS)

    freq = Counter(cell(s) for s, _ in live(load_all(matches=TRAIN_IDS)))
    games = load_all(matches=RIO_IDS)
    truth = (
        pd.read_csv("rio_labels.csv")
        .query('side=="all"')
        .set_index(["match", "map", "player"])
    )
    rows = []
    for threshold in (0, 1, 2, 5, 10, 20, 50, 100, None):
        estimates = {}
        fallback = 0
        for (match, level), rounds in games.items():
            total = Counter()
            for r in rounds:
                support = min(
                    freq[cell(s)] for s, _, _ in states(level, r) if s[1] and s[2]
                )
                shared = threshold is None or support < threshold
                fallback += int(shared)
                total.update(ledger(level, r, pooled if shared else fitted, cfg))
            for members in rounds[0]["teams"].values():
                for p in members:
                    estimates[match, level, p] = 100 * total[p] / len(rounds)
        model = pd.Series(estimates).reindex(truth.index)
        rows.append(
            [
                "always" if threshold is None else str(threshold),
                fallback,
                mean_absolute_error(truth.swing, model),
                r2_score(truth.swing, model),
            ]
        )
    result = pd.DataFrame(rows, columns=["min_count", "pooled_rounds", "mae", "r2"])
    print(result)
    result.to_csv("fallback.csv", index=False, float_format="%.8f", lineterminator="\n")


if __name__ == "__main__":
    main()
