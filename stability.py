"""Five series-grouped development folds and a playoff series bootstrap."""

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from calibrate import refine
from replay import load_all
from study import labels, metrics, run
from swing import probability


def folds():
    games = {k: v for k, v in load_all().items() if 2394971 <= k[0] < 2394996}
    truth = labels().query("match < 2394996").swing
    rows = []
    for i in range(5):
        fit = {k: v for k, v in games.items() if k[0] % 5 != i}
        val = {k: v for k, v in games.items() if k[0] % 5 == i}
        mask = truth.index.get_level_values(0) % 5 == i
        weights, shares = refine(fit, truth[~mask])
        y = truth[mask]
        yhat = run(val, probability(weights), **shares).reindex(y.index)
        rows.append(dict(fold=i, n=len(y), **shares, **metrics(y, yhat)))
    frame = pd.DataFrame(rows)
    print(frame.round(4).to_string(index=False))
    frame.to_csv("folds.csv", index=False, float_format="%.6f", lineterminator="\n")


def bootstrap():
    data = pd.read_csv("playoffs.csv")
    rng = np.random.default_rng(42)
    for truth, estimate in [("swing", "predicted"), ("rating", "rating_proxy")]:
        errors = (data[truth] - data[estimate]).abs().groupby(data.match)
        total = errors.sum().to_numpy()
        count = errors.size().to_numpy()
        indices = rng.integers(len(count), size=(10000, len(count)))
        mae = total[indices].sum(axis=1) / count[indices].sum(axis=1)
        print(
            estimate,
            "series bootstrap MAE percentiles",
            np.quantile(mae, [0.025, 0.975]),
        )


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        folds()
        bootstrap()
