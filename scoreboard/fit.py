"""Fit and independently test a proxy for individual CS2 map ratings."""

from pathlib import Path

import numpy as np
import pandas as pd

# Reserve the high-profile matchups before fitting any coefficients.
HELD_OUT = {
    "FURIA-Spirit",
    "Vitality-1win",
    "Natus Vincere-FUT",
    "Ninjas in Pyjamas-G2",
}
CORE = ["kills", "deaths", "adr", "kast", "mk"]
EXTRA = ["assists", "flash", "traded", "ok", "od", "cl"]
MODELS = {
    "K/D rates": CORE[:2],
    "Basic": CORE,
    "Basic + swing": CORE + ["swing"],
    "Extended": CORE + EXTRA,
    "Extended + swing": CORE + EXTRA + ["swing"],
}


def design(data):
    x = data.copy()
    for col in ["kills", "deaths", "mk", *EXTRA]:
        x[col] = data[col] / data.rounds
    x["constant"] = 1.0
    return x


def fit(train, features):
    cols = ["constant", *features]
    beta, _, rank, _ = np.linalg.lstsq(train[cols], train.rating, rcond=None)
    assert rank == len(cols)
    return pd.Series(beta, index=cols)


def assess(y, pred):
    error = pred - y
    return dict(
        mae=np.mean(abs(error)),
        rmse=np.sqrt(np.mean(error**2)),
        bias=np.mean(error),
        p90=np.quantile(abs(error), 0.90),
        within10=np.mean(abs(error) <= 0.1),
        r2=1 - np.sum(error**2) / np.sum((y - y.mean()) ** 2),
    )


def evaluate(data):
    assert data.notna().all().all()
    assert data.groupby("url").size().eq(10).all()
    assert (data.rounds >= 13).all() and (data.kast.between(0, 100)).all()
    x = design(data)
    holdout = x.series.isin(HELD_OUT)
    train, test = x[~holdout], x[holdout]
    for label, frame in [("train", train), ("test", test)]:
        print(
            label,
            len(frame),
            "players on",
            frame.url.nunique(),
            "maps in",
            frame.series.nunique(),
            "series",
        )
    print(test.series.unique())
    for name, features in MODELS.items():
        coefs = fit(train, features)
        predictions = test[coefs.index] @ coefs
        # Leave one entire series out per fold, including the reserved series.
        cv = pd.Series(index=x.index, dtype=float)
        for series, group in x.groupby("series"):
            beta = fit(x[x.series != series], features)
            cv.loc[group.index] = group[beta.index] @ beta
        print(name)
        print(
            pd.DataFrame(
                [assess(test.rating, predictions), assess(x.rating, cv)],
                index=["holdout", "leave-series-out"],
            )
            .round(5)
            .to_string()
        )
        print(coefs.round(7).to_dict())
        if name == "Basic + swing":
            print("Holdout MAE by series")
            print((test.rating - predictions).abs().groupby(test.series).mean())
            print("Largest miss", (test.rating - predictions).abs().max())


if __name__ == "__main__":
    evaluate(pd.read_csv(Path(__file__).with_name("maps.csv")))
