# Reconstructing Round Swing

HLTV publishes player totals for each map. A total hides dozens of individual events, so different models can produce the same number. OpenRating uses round outcomes to anchor a win probability model, then tests which rules reproduce the player totals.

## Public rules and modeling choices

HLTV's [introduction](https://www.hltv.org/news/42485/introducing-rating-30) describes how changes in round win probability give each kill its value. Its [adjustment notes](https://www.hltv.org/news/43047/rating-30-adjustments-go-live) explain how the remaining probability is shared when opponents survive. The [2026 update](https://www.hltv.org/news/45596/rating-30-receives-small-accuracy-improvements) covers the defuse deadline, post-plant credit and kills that would reduce the killer's win probability.

The following equations implement our interpretation. The probability curve, equipment thresholds, timing conventions and fitted player shares are independent estimates. HLTV does not supply event-level labels for this study.

### 1. Estimate the chance of a T win

At freeze end, after a plant and after each live death, construct a state with map, T and CT players alive, plant status and both teams' starting equipment values. Recompute the chance after each change. Let `d = T − CT`, `l = (10 − T − CT) / 8` and `b = 1` after a plant, zero otherwise.

Group average starting equipment per player into three tiers below $1,000, from $1,000 to below $3,250, and $3,250 or higher. Let `e` be positive for a T advantage and negative for a CT advantage. Use magnitude 0 for equal tiers, 0.10 for low vs middle, 0.28 for middle vs high and 1 for low vs high. These are coarse approximations. The model discounts economy as fewer players remain.

```text
P(T wins) = 1 / (1 + exp(−w · x))

x = [1, d, d·l, l, b, b·l, b·d, e, e·l, e·b, 0.12·e·d²,
     0.35 × seven map indicators,
     0.08·d³, 0.4·d·l², 0.3·|d|, 0.4·b·|d|, 0.08·e²·d, 0.35·l²]
```

[model.json](model.json) holds the weights in that order. The indicators follow Anubis, Mirage, Dust2, Inferno, Overpass, Ancient and Nuke. An unknown map gets zero for all seven. If the CTs are eliminated the estimate is 1. If all Ts are eliminated it is 0. That shortcut can miss a T win after a plant.

### 2. Transfer the change to players

Use the killer's team perspective. For a T kill, the value is `max(0, P_after − P_before)`. For a CT kill, reverse the subtraction. The victim loses that amount. Give the killer the full positive value initially, then redistribute the applicable shares. Damage contributors include the killer. A player can receive credit through more than one route.

| Allocation | Ordinary kill | Trade kill |
| --- | ---: | ---: |
| Proportional to damage | 57.38% | 36.91% |
| Most recently traded teammate | — | 39.82% |
| Flash assister if present | 8.87% | 8.87% |
| Finisher | All remaining credit | All remaining credit |

For example, without a flash or trade, if another player did 60 of 100 damage, that player gets 60% × 57.38% = 34.43% of the event. The finisher gets 65.57%. If the victim killed a teammate in the last five seconds, the most recent such teammate earns the trade share even if they did no damage. Unused shares stay with the finisher. Friendly kills have their own debit rule below.

A plant changes the state without paying anyone directly. We reset the list of contributions eligible for the closing distribution when the bomb goes down. On T wins we stop recording late kills when a defuse is infeasible, assuming a 40-second timer, 64 ticks per second and 5 seconds with a kit or 10 without. The local demo parser checks for active defuses. The research tables lack that flag, so the benchmark uses an approximation.

### 3. Settle the round

If opponents survive, calculate the remaining distance from the winners' estimated probability to 100%. The surviving losers split that cost evenly in this model. On the winning side, normalize each nonempty group internally and divide the remaining value among the active groups.

| Eligible group | Weight | Within the group |
| --- | ---: | --- |
| Clutch winner | 1 | Last winner left against at least one opponent |
| Positive kill contributions | 2 | Proportional to credit, post-plant only if planted |
| Defuser | 1 | Player credited with the defuse |
| Survivors | 1 | Equal shares |

A player can qualify in multiple groups. If none qualify we split the remainder evenly among the winners. The final player value in percentage points per round is `100 × sum(net round transfers) / rounds played`. The replay model assumes a fixed lineup.

### 4. Estimate Rating 3.0

[rating.py](rating.py) uses the [separate scoreboard regressions](scoreboard/README.md). Replay-derived inputs include kill and death rates, damage per round, the fraction of rounds with multiple kills, estimated KAST and optionally reconstructed Swing. We approximate KAST by counting rounds with a kill, survival, flash assist, at least 40 damage to an eliminated opponent or a trade within five seconds. This proxy lacks HLTV's internal duel-level economy adjustments and normalizations.

## Fitting and evaluation

The [labels](cologne.csv) cover 32 series in the later stages of the [IEM Cologne Major](https://www.hltv.org/results?event=8301). Each player row links to the source match. [replay.py](replay.py) joins 93 parsed replay fragments by series and map. We normalize the techno/techno4k alias. All 830 player kill totals match. Mean absolute differences are 0.005 deaths, 0.054 damage per round and 2.88 percentage points of KAST.

1. Reserve series 2394996–2395002 for evaluation. This leaves 25 development series, 64 maps and 1,394 rounds. The seven playoff series contain 19 maps and 455 rounds. Players and teams can appear in both groups.
2. Fit logistic regression to live states and actual round winners. Each state counts as one observation, so rounds with more events contribute more observations.
3. [calibrate.py](calibrate.py) uses sparse matrices to map changes in probability to player totals. Minimize squared deviations from development Swing labels plus a regularization penalty toward the initial curve and starting credit shares. Penalize shares exceeding the available pool and normalize if needed. During optimization the closing allocation uses proxy weights to keep the matrix fixed. Final evaluation recomputes it with the fitted parameters.
4. Choose the trade window by minimizing root mean squared error (RMSE) on development series 2394991–2394995 after fitting to earlier series. Refit on all 25 development series. [stability.py](stability.py) rotates five development folds grouped by match ID modulo five.
5. Score the playoffs using replay data alone. The rating coefficients came from a separate, later December sample. This is retrospective reconstruction. No playoff labels entered coefficient fitting. Earlier playoff results were inspected during development, including the investigation of nonzero totals below, so this is an exploratory evaluation. An untouched second tournament would give stronger evidence.

## What the evidence supports

### Trade window and credit

| Window in seconds | 3 | 4 | 5 | 6 | 7 | 9 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Development RMSE in points | 1.093 | 1.086 | **1.061** | 1.066 | 1.099 | 1.135 |

Six seconds edged out five on mean absolute error by under 0.001 points. Five is a reasonable working value. The available data cannot establish an exact cutoff. Across [five folds](folds.csv), the trade share ranged from 38.2% to 41.1%, ordinary damage from 53.3% to 60.2%, trade damage from 32.3% to 39.6% and flash credit from 7.5% to 10.6%.

### What happens if a rule is removed?

The table uses all 190 playoff observations. Each experiment changes one rule while retaining the other fitted parameters. The outcome-only row swaps in the original probability model trained on round winners. The plant experiment distributes the jump equally among living teammates on each side.

| Variant | Swing MAE in points | RMSE |
| --- | ---: | ---: |
| Full reconstruction | 0.900 | 1.163 |
| Give the finisher all kill credit | 1.417 | 1.823 |
| Treat all buys as equal | 1.156 | 1.448 |
| Remove damage sharing | 1.138 | 1.439 |
| Treat trades like ordinary kills | 1.103 | 1.359 |
| Skip closing credit | 1.092 | 1.423 |
| Outcome-only probability | 0.971 | 1.256 |
| Pay for the plant directly | 0.948 | 1.222 |
| Ignore friendly penalties | 0.916 | 1.182 |
| Remove flash credit | 0.891 | 1.167 |

Sharing credit, economy and closing the round materially affect predictions. Removing flashes slightly improves MAE and slightly worsens RMSE. The data are weak evidence for any specific flash percentage. These changes interact and their effects cannot simply be added.

### Why some maps have a negative total

[The balance audit](balance.csv) adds all ten published Swing numbers on each map. On 68 maps without a live, non-world friendly death, each sum is within 0.02 points of zero. Of 15 maps with such a death, 14 have a sum below −0.03 points. For example, on [Inferno in the grand final](https://www.hltv.org/matches/2395002/furia-vs-falcons-iem-cologne-major-2026), the sum was −2.42.

We model a friendly death by charging the team's lost probability without paying the other team. We split that cost evenly between attacker and victim, assigning a self-inflicted death entirely to the player. World deaths update the state without this charge. The map-level predicted and observed sums have correlation 0.976 over 83 maps. The many near-zero maps contribute to this result.

[audit.py](audit.py) compares three allocations on all 830 observations. An equal split gives 0.813 MAE, victim alone 0.816 and attacker alone 0.816. This small, exploratory difference does not resolve who HLTV charges. The aggregate imbalance provides much stronger evidence for a debit than for a particular split.

### Uncertainty and misses

The reconstructed sign agrees with the published sign for 177 of 190 player-map rows. The largest Swing miss was MAJ3R on [Nuke against FURIA](https://www.hltv.org/matches/2395000/aurora-vs-furia-iem-cologne-major-2026), with −3.47 estimated and −7.32 published. The largest rating miss was 0.359.

Resampling seven entire playoff series with replacement 10,000 times gives 2.5th to 97.5th percentile MAE ranges of 0.813–0.980 percentage points for Swing and 0.058–0.081 for rating. These describe variation within this event. They exclude refitting uncertainty, parser differences, changes to the game and transfer to other tournaments.
