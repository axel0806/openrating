"""Fit a win-probability surface to map totals, regularized towards round results."""

from collections import Counter

import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import coo_matrix
from scipy.special import expit

from swing import (
    T,
    closing_shares,
    features,
    probability,
    split_kill,
    states,
    train,
)


def compile_events(games, index, seed, window):
    """Fixed sparse event transfers. Re-evaluate nonlinear closing shares in the scorer."""
    predict = probability(seed)
    rewards = [[], [], [], [], []]
    lookup = {key: i for i, key in enumerate(index)}
    state_ids = {}
    before, after, sign = [], [], []

    def event(a, b, direction):
        before.append(state_ids.setdefault(a, len(state_ids)))
        after.append(state_ids.setdefault(b, len(state_ids)))
        sign.append(direction)

    def transfer(group, p, w):
        rewards[group].append(
            (lookup[(match, level, p)], len(before) - 1, 100 * w / len(rs))
        )

    for (match, level), rs in games.items():
        for r in rs:
            winners = set(r["teams"][r["winner"]])
            past = []
            clutch = {}
            old = None
            paid = Counter()
            for s, e, alive in states(level, r):
                if len(alive & winners) == 1 and alive - winners:
                    clutch = {next(iter(alive & winners)): 1}
                if e is None:
                    paid.clear()
                elif e["killer"]:
                    direction = 1 if e["killer"] in r["teams"][T] else -1
                    event(old, s, direction)
                    transfer(0, e["victim"], -1)
                    transfer(0, e["killer"], 1)
                    for i in range(4):
                        shares = split_kill(e, past, *np.eye(4)[i], window)
                        for p, w in shares.items():
                            transfer(i + 1, p, w)
                        transfer(i + 1, e["killer"], -1)
                    for p, w in split_kill(
                        e, past, 0.5, 0.08, 0.36, 0.3, window
                    ).items():
                        paid[p] += w * max(0, direction * (predict(s) - predict(old)))
                    past.append(e)
                elif e.get("friendly"):
                    event(old, s, -1 if e["victim"] in r["teams"][T] else 1)
                    transfer(0, e["friendly"], -0.5)
                    transfer(0, e["victim"], -0.5)
                old = s
            losers = alive - winners
            if losers:
                win_t = r["winner"] == T
                end = (level, int(win_t), int(not win_t), 0, 0, 0)
                event(s, end, 1 if win_t else -1)
                for p, f in closing_shares(r, alive, paid, clutch).items():
                    transfer(0, p, f)
                for p in losers:
                    transfer(0, p, -1 / len(losers))
    matrices = []
    for group in rewards:
        row, col, value = zip(*group)
        matrices.append(
            coo_matrix((value, (row, col)), shape=(len(index), len(sign))).tocsr()
        )
    X = np.array([[1, *features(s)] for s in state_ids])
    boundary = np.array([1 if s[2] == 0 else 0 if s[1] == 0 else -1 for s in state_ids])
    return matrices, X, boundary, np.array(before), np.array(after), np.array(sign)


def refine(games, truth, window=5, penalty=1):
    seed = train(games)
    matrices, X, boundary, pre, post, direction = compile_events(
        games, truth.index, seed, window
    )
    initial = np.r_[seed, 0.45, 0.1, 0.3, 0.3]
    scale = np.array(
        [
            0.3,
            0.5,
            0.8,
            0.5,
            0.7,
            0.8,
            0.5,
            1.5,
            1.5,
            1.5,
            2.0,
            *([0.45] * (len(seed) - 11)),
            0.3,
            0.15,
            0.25,
            0.25,
        ]
    )

    def residual(params):
        p = np.where(boundary < 0, expit(X @ params[:-4]), boundary)
        delta = np.maximum(0, (p[post] - p[pre]) * direction)
        estimate = sum(
            f * (matrix @ delta) for f, matrix in zip([1, *params[-4:]], matrices)
        )
        return np.r_[
            estimate - truth.values,
            penalty * (params - initial) / scale,
            100 * max(0, sum(params[-3:]) - 1),
            100 * max(0, sum(params[-4:-2]) - 1),
        ]

    params = least_squares(
        residual, initial, bounds=([-np.inf] * len(seed) + [0] * 4, np.inf), max_nfev=40
    ).x
    shares = params[-4:] / max(1, sum(params[-3:]), sum(params[-4:-2]))
    return params[:-4], dict(
        zip(["damage", "flash", "trade", "trade_damage"], shares), window=window
    )
