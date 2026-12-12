"""Fit one log-odds correction per map, live player counts and plant status."""

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import lsmr
from scipy.special import expit, logit

from fourth import ledger
from openrating import TRAIN_IDS, load_model
from replay import load_all
from second import prediction, sides
from swing import states


def sensitivity(cfg):
    """Measure how a small change in each state affects every player's balance."""
    predict = prediction(cfg)
    truth = sides()
    index = {k: i for i, k in enumerate(truth.index)}
    cols = {}
    entries = []
    base = np.zeros(len(index))
    h = 0.00001
    games = load_all(matches=TRAIN_IDS)
    if len(games) != 179:
        raise ValueError("Missing development matches")
    for (m, level), rounds in games.items():
        for r in rounds:
            ix = {p: index[m, level, p, s] for s in r["teams"] for p in r["teams"][s]}
            original = ledger(level, r, predict, cfg)
            for p, v in original.items():
                base[ix[p]] += v
            for state, _, _ in states(level, r):
                if not (state[1] and state[2]):
                    continue
                val = predict(state)
                bump = h * 4 * val * (1 - val)

                def perturbed(s, state=state, bump=bump):
                    return predict(s) + (bump if s == state else 0)

                varied = ledger(level, r, perturbed, cfg)
                j = cols.setdefault(state[:4], len(cols))
                for p, row_index in ix.items():
                    diff = varied[p] - original[p]
                    if diff:
                        entries.append((row_index, j, diff / h))
    row, col, value = zip(*entries)
    a = coo_matrix((value, (row, col)), shape=(len(index), len(cols))).tocsr()
    weights = np.sqrt(10 / truth.rounds.values)
    residual = truth.swing.values * truth.rounds.values / 100 - base
    return a.multiply(weights[:, None]), residual * weights, list(cols)


def main():
    a, y, keys = sensitivity(load_model())
    beta = lsmr(a, y, damp=10, atol=1e-8, btol=1e-8)[0]
    shifts = dict(zip(keys, 4 * beta))
    df = pd.read_csv("probabilities.csv")
    change = [shifts.get(tuple(k), 0.0) for k in df[["map", "t", "ct", "plant"]].values]
    p = expit(logit(df.fitted) + change)
    # Preserve the ordering of live states across all nine equipment pairs.
    grid = p.to_numpy().reshape(7, 5, 5, 2, 3, 3)
    print(
        "Violations",
        sum((np.diff(grid, axis=1) < 0).ravel()),
        sum((np.diff(grid, axis=2) > 0).ravel()),
    )
    df["refined"] = np.minimum.accumulate(
        np.maximum.accumulate(grid, axis=1), axis=2
    ).ravel()
    df.to_csv("refined.csv", index=False, float_format="%.8f", lineterminator="\n")


if __name__ == "__main__":
    main()
