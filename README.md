# OpenRating

[![Check estimates](https://github.com/axel0806/openrating/actions/workflows/test.yml/badge.svg)](https://github.com/axel0806/openrating/actions/workflows/test.yml)

Estimate **Round Swing, Rating 3.0 and KAST** from a Counter-Strike 2 server demo. Inspect a round to see how each event changed the odds and how much credit each player received.

[Win probability explorer](win_chart.html) · [Swing and KAST formulas](SWING.md) · [Rio results](fourth.csv) · [Model weights](openrating.json)

OpenRating is an independent reconstruction. The public data support the mechanism and a close approximation. HLTV's exact lookup tables and rating weights remain private.

## OpenRating 1.0

[Latest stable release](https://github.com/axel0806/openrating/releases/latest) ? [Go API](openrating.go) ? [Python CLI](demo.py)

The first stable release packages the version 4 research model. The release number identifies the software. The research version identifies the scoring experiment.

To score decoded rounds inside a Go app, run `go get github.com/axel0806/openrating@v1.0.0`. The library requires Go 1.23 or newer and embeds all model data. It runs offline with no Python runtime or external dependencies.

```go
import "github.com/axel0806/openrating"

func score(rounds []openrating.Round) (map[string]openrating.Splits, error) {
    return openrating.Analyze("de_mirage", rounds)
}
```

Supply one complete 5v5 map with stable player IDs. Each result contains `All`, `T` and `CT` scores with rounds, estimated rating, Swing in percentage points per round, KAST and its timing range. Use `openrating.Version` to identify the embedded version. [StrafeAccuracy](https://github.com/axel0806/strafeaccuracy) uses these scores alongside movement statistics.

Run `python go_parity.py` to compare synthetic rounds in Go and Python. Add `--archive` after fetching the replay study to check all 249 maps on identical events. This tests the scoring logic. Different parsers can extract different event data. Run `python go_parity.py --refresh` after retraining to refresh the fallback odds for unseen maps.

## Try it without Python

Download [win_chart.html](win_chart.html) and open it locally. Change the equipment, players alive, plant state or side that gets a kill. Select any map to compare the fitted odds with the number of real rounds behind each state.

For example, with both teams fully equipped, an opening T kill on Mirage raises the estimate from **47.96% to 68.75%**. The resulting 20.79 percentage points are shared among contributors. A player receiving the entire gain on a 20-round map would add about 1.04 points to their average.

Only have a scoreboard? Download [the scoreboard calculator](scoreboard/calculator.html). Its [simpler regression](scoreboard/README.md) accepts published Swing or works without it.

## Analyze a demo

Clone the project and create a virtual environment using Python 3.13.

```sh
git clone https://github.com/axel0806/openrating.git
cd openrating
python -m venv .venv
```

Activate it with `.\.venv\Scripts\Activate.ps1` in Windows PowerShell or `source .venv/bin/activate` on macOS and Linux. Then run

```sh
python -m pip install -r requirements.txt
python demo.py path/to/map.dem --sides --round 7
```

The command prints the ten players' estimated Swing, rating and KAST. If trade timing could change a player's KAST, the output includes the possible range. Both flags are optional.

- `--sides` adds T and CT breakdowns, including overtime.
- `--round 7` prints the seventh round's T win probability before and after each scored event, signed player transfers in percentage points, and the final balance.
- The parser accepts `.dem`, `.dem.gz` and `.dem.zst`. Compressed replays expand to temporary storage with a 3 GiB limit.
- Use one complete competitive 5v5 server demo with ten stable, distinct player names. The model assumes 64 ticks per second and a 40-second bomb timer. Unseen maps fall back to shared coefficients.

Scoring runs locally. No upload, API token, model training or research archive is required.

## Accuracy on IEM Rio

Version 4 estimates the cost of failed trades and updates the win probabilities for each map. We fit the parameters on 179 maps from Cologne and Astana. We examined Rio errors while developing version 4, so these results are retrospective. The [frozen version 3 comparison](RESEARCH.md) preserves the original tournament test.

| Metric across 700 player-map scores | Mean absolute error | 90th percentile error | R² |
| --- | ---: | ---: | ---: |
| Round Swing | 0.558 pp | 1.176 pp | 0.9768 |
| Rating 3.0 | 0.0400 | 0.0827 | 0.9854 |
| KAST | 0.167 pp | 0.047 pp | 0.9961 |

Of the 700 estimates, 599 were within one percentage point of published Swing, 665 were within 0.10 rating and 680 matched the displayed KAST. A few one-round KAST misses pull the mean above the 90th percentile. See [the complete results](fourth.csv) and [uncertainty analysis](SWING.md#how-close-is-it).

The benchmark uses replay tables parsed with awpy. The local demo command uses demoparser2 directly and was smoke-tested separately. Raw-demo accuracy, player substitutions and other patches remain unverified.

## How the research works

- [Version 4](SWING.md) explains the revised transfers, calibration, trade clock and remaining uncertainty.
- [Versions 1 to 3](RESEARCH.md) covers the experimental design, competing rules, uncertainty and known errors.
- [Probability table](refined.csv) contains observed win counts and fitted odds for 3,150 game states. [Opening odds](openings.csv) and [independently inferred starting odds](implied.csv) give two ways to inspect map effects.
- [Rule comparisons](rules.csv) test different trade windows, credit assignments and bomb plant rules.
- [Initial study](METHODS.md) and [playoff explorer](explorer.html) preserve the first model. [Astana results](astana.csv) compare the first and second versions.

## Reproduce the results

The tests and scoreboard study use only included files.

```sh
python -m unittest -v
python scoreboard/fit.py
python win_chart.py
```

For the full replay study, install curl and allow at least 6 GB of space. The following commands download the selected tables, reproduce the first two studies, fit the current model and evaluate it on Rio. They overwrite generated model and result files.

```sh
python fetch.py --astana --rio
python study.py
python stability.py
python audit.py
python validate.py --rules --train --evaluate
python openrating.py
python rio.py
python balance_fit.py
python clock_audit.py
python refine.py
python benchmark.py
python fallback.py
python win_chart.py
```

[fetch.py](fetch.py) downloads selected ZIP entries from [zhangx1ang's CS2 S-tier demo tables, Part A](https://www.kaggle.com/datasets/zhangx1ang/cs2-s-tier-demos-member-a), checks CRCs and skips existing files. It expects a specific archive size. If range requests fail, extract `bomb.parquet`, `damages.parquet`, `kills.parquet`, `rounds.parquet` and `ticks.parquet` into `.cache/<match ID>/m<number>_de_<map>/` for the IDs in [observations.csv](observations.csv) and [rio_labels.csv](rio_labels.csv). Keep every fragment. Clear generated `events-v5.json` files after changing tables.

[replay.py](replay.py) joins 269 fragments into 249 maps across 103 series. In the label snapshots the replay names techno4k, sh1r0 and chay correspond to techno, sh1ro and chayJESUS where applicable. Row URLs point to the public match pages. Numerical fits may differ slightly across platforms.

## Sources

HLTV describes [Rating 3.0](https://www.hltv.org/news/42485/introducing-rating-30), the [credit distribution changes](https://www.hltv.org/news/43047/rating-30-adjustments-go-live) and the [2026 accuracy update](https://www.hltv.org/news/45596/rating-30-receives-small-accuracy-improvements). Match results are from [Cologne](https://www.hltv.org/results?event=8301), [Astana](https://www.hltv.org/results?event=8049) and [Rio](https://www.hltv.org/results?event=8242). Raw demos and third-party replay archives are excluded. OpenRating is unaffiliated with HLTV, Valve and the tournament organizers.
