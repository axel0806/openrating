# OpenRating

[![Check estimates](https://github.com/axel0806/openrating/actions/workflows/test.yml/badge.svg)](https://github.com/axel0806/openrating/actions/workflows/test.yml)

Estimate **Round Swing and Rating 3.0** from a Counter-Strike 2 server demo. Inspect how much each kill changed the round, who shared the credit and how the estimates compare with published player scores.

[How Swing works](METHODS.md) · [Fitted parameters](model.json) · [Interactive results](explorer.html) · [Scoreboard calculator](scoreboard/calculator.html)

OpenRating is an independent reconstruction. The code and data let you test the assumptions. HLTV's exact probabilities and internal rating coefficients remain unknown.

## Try it

With Python 3.13 installed, clone this repository and activate a virtual environment.

```sh
git clone https://github.com/axel0806/openrating.git
cd openrating
python -m venv .venv
```

On Windows PowerShell use `.\.venv\Scripts\Activate.ps1`. On macOS or Linux use `source .venv/bin/activate`. Then run

```sh
python -m pip install -r requirements.txt
python demo.py path/to/map.dem --round 7
```

The command prints the ten players' estimated Swing and rating. The optional `--round` argument adds a ledger showing win probability before and after each scored event, the credit split and each player's net contribution. Round numbers start at one.

- Accepts `.dem`, `.dem.gz` and `.dem.zst`. Compressed demos expand to temporary storage with a 3 GiB limit.
- Use one complete competitive 5v5 server replay with ten stable, distinct player names. Reconnects, substitutions, custom rules and round restarts can affect parsing.
- Scoring runs locally. No upload, API token, model training or research dataset is required.

**Only have a scoreboard?** Download [calculator.html](scoreboard/calculator.html) and open it in your browser. Enter published Swing if available or leave it blank for the five-stat regression. See [the formulas and evaluation](scoreboard/README.md).

## Why an opening kill can be worth 22 points or 3

Consider a T opening kill on Mirage. Both sides start with five players, the bomb is unplanted and the Ts have a full buy.

| CT equipment | T win chance before | After | Change |
| --- | ---: | ---: | ---: |
| Full buy | 44.22% | 66.70% | +22.48 pp |
| Eco | 94.28% | 97.18% | +2.90 pp |

The model gives the same kill less weight when the round was already very likely to go the Ts' way. It divides the change among the finisher, damage contributors, flash assister and traded teammate. A player who earns all 22.48 percentage points in one round adds **+1.12 points** to their average on a 20-round map, before other events.

## How close does it get?

The replay experiment used 1,849 rounds on 83 maps at the [IEM Cologne Major](https://www.hltv.org/results?event=8301). We fit Swing on 64 maps and evaluated on the other 19, covering all seven playoff series. These 190 player-map predictions use reconstructed inputs throughout.

| Target | Mean absolute error | 90th percentile absolute error | R² |
| --- | ---: | ---: | ---: |
| Round Swing | **0.900 pp** | 2.032 pp | 0.921 |
| Rating with reconstructed Swing | **0.0685** | 0.143 | 0.927 |
| Rating without Swing | 0.1075 | 0.225 | 0.812 |

Download [explorer.html](explorer.html) and open it locally to compare predictions interactively. The [row-level results](playoffs.csv) include links to the original scoreboards. The rating regression was trained on a separate [500-row scoreboard sample](scoreboard/maps.csv). In that study, supplying published Swing produced 0.052 rating error on 80 test rows. That easier test measures only the final regression.

The replay benchmark uses parsed tournament tables. The local demo command uses a separate parser and has been smoke-tested on a server replay. Its accuracy on raw demos has not been measured independently. The [methodology](METHODS.md) covers changes made during development, uncertainty, failure cases and the evidence for each rule.

## Reproduce the research

From the repository root, the following checks use only the included data.

```sh
python -m unittest -v
python scoreboard/fit.py
python -c "from stability import bootstrap; bootstrap()"
```

To refit Swing, allow about 2 GB for the selected replay tables and have curl available on your PATH.

```sh
python fetch.py
python study.py
python stability.py
python audit.py
python explorer.py
```

1. [fetch.py](fetch.py) reads selected byte ranges from [zhangx1ang's CS2 S-tier demo tables, Part A](https://www.kaggle.com/datasets/zhangx1ang/cs2-s-tier-demos-member-a). It checks ZIP entry CRCs and skips existing files. The archive size is pinned. If the archive changes or range access fails, download the dataset manually and copy the five tables `bomb.parquet`, `damages.parquet`, `kills.parquet`, `rounds.parquet` and `ticks.parquet` into `.cache/<match ID>/m<number>_de_<map>/` for IDs 2394971 through 2395002. Keep every fragment.
2. [study.py](study.py) reads [cologne.csv](cologne.csv), caches parsed events, fits the curve and shares, and regenerates [model.json](model.json) and [playoffs.csv](playoffs.csv). Clear generated `events-v4.json` files if you change the input tables. Numerical results may vary slightly across platforms.
3. [stability.py](stability.py) writes [five development folds](folds.csv) and bootstraps the playoff errors by series. [audit.py](audit.py) writes the [map balance audit](balance.csv). [explorer.py](explorer.py) rebuilds the offline chart from the predictions.

## Sources

HLTV describes [Rating 3.0](https://www.hltv.org/news/42485/introducing-rating-30), the [credit distribution changes](https://www.hltv.org/news/43047/rating-30-adjustments-go-live) and the [2026 accuracy update](https://www.hltv.org/news/45596/rating-30-receives-small-accuracy-improvements). Each observation links to its public match or map. The replay study uses the awpy tables credited above. Raw demos and third-party replay archives are excluded. OpenRating is unaffiliated with HLTV, Valve and the tournament organizers.
