# OpenRating

Independent research into CS2 match ratings. This repository distinguishes predictions made from published scoreboard columns from reconstructions made with replay events. Neither is an official HLTV implementation.

## Scoreboard model

[Calculator](scoreboard/calculator.html) · [Study and formulas](scoreboard/README.md) · [Fit script](scoreboard/fit.py) · [Data with source links](scoreboard/maps.csv)

Download the calculator and open it locally. Try a published Round Swing or leave it blank for the separately fitted five-stat estimate. The six-input model averaged 0.052 rating points of absolute error on 80 held-out player-map scores. This uses published Swing, so it only tests the final prediction step.

## Reproduce the scoreboard experiment

Use Python 3.11 or newer. From the repository root run

```sh
python -m pip install numpy pandas
python scoreboard/fit.py
```

The sample covers two days of play. A good fit to aggregate data cannot identify proprietary coefficients, causal effects or performance on another patch. The cited third-party data and methods belong to their respective sources.
