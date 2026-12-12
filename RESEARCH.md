# Round Swing and Rating 3.0 reconstruction, versions 1 to 3

See [version 4](SWING.md) for the current scorer and results.

[Try the state inspector](win_chart.html) · [State counts](probabilities.csv) · [Version 3 weights](openrating.json) · [Rio predictions](rio.csv)

The public descriptions explain the mechanism. The uncertain part is the table of round win probabilities and the division of credit inside a team. These experiments recover estimates from round results, player totals and the separate T and CT scoreboards. All percentages in the output use percentage points per round.

## Three experiments

| Version | Data used to fit the replay model | Evaluation | Swing MAE | Rating MAE |
| --- | --- | --- | ---: | ---: |
| 1 | Cologne, 64 maps | Cologne playoffs, 19 maps | 0.900 | 0.0685 |
| 1 | Same | Astana, 96 maps | 0.888 | 0.0678 |
| 2 | Cologne, 83 maps | Astana, 96 maps | 0.727 | 0.0562 |
| 2 | Same | Rio, 70 maps | 0.668 | 0.0586 |
| 3 | Cologne and Astana, 179 maps | Rio, 70 maps | 0.660 | 0.0436 |

Compare versions on the same event. The first experiment used a separate December scoreboard regression for rating. [Version 1 notes](METHODS.md) describe that historical model, including its initial exclusion of direct plant credit. The [Astana comparison](astana.csv) was run with the second model frozen at commit db440fb. Astana subsequently became training data. The [Rio comparison](rio.csv) uses the third model frozen at fe79f1c. Teams and players can recur. The project reconstructs historic scores retrospectively and does not forecast outcomes.

On Rio, 645 of 700 ratings fell within 0.10. Swing had the correct sign on 664 rows. The errors at the 90th percentile were 1.387 points of Swing and 0.093 rating. The largest misses were 3.884 and 0.184 respectively. Supplying the published side Swing values reduced rating MAE to 0.0334. The remaining error has sources outside the Swing estimate.

## How to measure the value of a kill

HLTV [describes](https://www.hltv.org/news/42485/introducing-rating-30) a probability comparison, including the map, both sides' equipment, surviving player counts and plant status. For a live kill we compute

```text
P = estimated chance that T wins
T kill value  = max(0, P_after  − P_before)
CT kill value = max(0, P_before − P_after)
```

The [2026 changes](https://www.hltv.org/news/45596/rating-30-receives-small-accuracy-improvements) describe exceptions for the defuse deadline, post-plant distributions and adverse probability changes. See [the state transitions](swing.py) for the timer approximation. We treat an empty side as eliminated even after a plant. This can miss a T win when the bomb explodes after all Ts die.

### Observed vs fitted probability

Each row of [probabilities.csv](probabilities.csv) is a map, T count, CT count, plant flag and two starting equipment tiers. Tier 0 means under $5,000 per team, 1 means $5,000 to below $16,450, and 2 means $16,450 or more. We measure at freeze end. These thresholds are estimated proxies. We explored the full-buy boundary using the error on team totals. There is no evidence for a unique exact threshold.

The table contains 28,455 live state observations in 3,966 training rounds. One round can contribute many states. A blank observed rate means there was no example. Of 3,150 possible cells, 1,298 were empty. Even an observed 100% is weak evidence when only two rounds reached that state. The map inspector shows both the counts and the fitted probability.

The starting logit is the regularized logistic curve in [the first model](model.json), evaluated with the revised tier boundary. [second.py](second.py) adds learned terms for player counts and plant state, map, buy pair, and interactions between map, buy, plant and the number alive. These additions share information across sparse cells. There is no new observation input at scoring time.

[Calibration](second.py) compiles replay events into sparse transfer matrices. It minimizes squared errors in side totals weighted inversely by rounds, with a penalty on deviations from the starting values. The code computes the gradient through the probability changes. Three passes refresh the allocation of plant and end-of-round credit. The fitted curve is optimized for Swing reconstruction. Its probabilities should be treated as estimates of the scoring system.

### Does the map help?

[rio.py](rio.py) keeps the player credit rules fixed and changes how probabilities are obtained. The map-neutral comparison averages the seven maps for every state without refitting. All empirical variants use the training events only.

| Probability source | Rio Swing MAE | Brier score for round outcomes |
| --- | ---: | ---: |
| Fitted, map-specific | 0.660 | 0.13447 |
| Fitted, seven-map mean | 0.674 | 0.13409 |
| Observed across maps, with 20 prior observations | 0.819 | 0.13421 |
| Observed by map, with 100 pooled observations | 0.857 | 0.13445 |
| Observed by map, with 5 pooled observations | 1.175 | 0.13662 |

The pooled prior uses the neutral model. For map-level estimates the pooled rate supplies the indicated number of pseudo-observations. Lower is better for both metrics. The Brier score measures how close probabilities were to actual round outcomes over live states. Map terms improved the match to published Swing in 18 of 30 series. The observed mean improvement was 0.0137 points. Resampling whole series 10,000 times gave a 2.5th–97.5th percentile range of 0.0024–0.0266. The outcome score slightly favored the neutral model. This distinguishes matching the rating calculation from predicting which team wins.

### Recovering the starting probability independently

When all probability changes are allocated and the winning team finishes at 100%, successive changes cancel. Summing all five T players' Swing over the rounds they played together gives a constraint independent of the credit split.

```text
sum(initial T win probabilities) =
    T rounds won − rounds played × sum(five T Swing values) / 100
```

[balance_fit.py](balance_fit.py) excludes groups with friendly or world deaths through round end, counts the nine buy combinations per map and solves these linear equations with robust loss and a weak prior. This is a separate diagnostic. It does not feed the released scorer. Only the well-represented full-vs-full results are published in [implied.csv](implied.csv). The estimates range from 44.32% on Overpass to 53.46% on Anubis. The corresponding fitted values are 45.03% and 53.73%.

On 101 eligible Rio team-side groups the median absolute error in the summed probabilities was 0.00084 expected wins. In 79 groups it was below 0.003. The 90th percentile reached 0.2175. That large tail is consistent with occasional misclassified buys or incomplete event handling. The identity requires all transfers to be accounted for and is not guaranteed in every round.

## Who gets credit?

The victim loses the full kill value. Start with the entire gain on the finisher. Transfer 58.8% in proportion to damage dealt, including the finisher's own damage. For a trade the damage pool falls to 39.2% and the earliest eligible teammate who died receives 38.2%. A recorded flash assist gets 10.6% when present. Unallocated shares stay with the finisher. These are fitted estimates, and overlapping contributors may qualify more than once.

The [rule comparison](rules.csv) uses five groups of whole Cologne series. It measures the first calibration pass. Those comparisons are exploratory because the initial curve used some of the same games. Six seconds gave the lowest map error among the tested trade windows with earliest-death attribution. Nearby windows were close. KAST uses a separate 5.5-second approximation and the recorded non-flash assist. On Rio, 671 of 700 KAST estimates match the displayed percentage within 0.051 points.

HLTV's [advanced statistics page](https://www.hltv.org/stats/players/advanced/21167/donk?csVersion=CS2) includes plants and round ends in team adjustments. Our plant gain goes mostly to prior T contributors, and the cost mostly follows earlier CT losses. If there are no eligible contributions the affected pool is split equally across that side. Allocating the entire plant change by prior gains and losses had nearly identical development error to fitting several pools. Restricting the transfer to living players performed worse. The exact split remains uncertain.

[Closing credit](https://www.hltv.org/news/43047/rating-30-adjustments-go-live) uses group weights of one for a clutch winner, two for positive kill contributions, one for a defuse and one for survivors. Empty groups are skipped. When the bomb has been planted, only subsequent kill contributions count toward closing credit. Surviving losers split the remaining debit. A team kill incurs a separate cost, with about 63% charged to the attacker in the fit. There are few examples of these penalties.

## How the final rating is estimated

For all 2,490 player-map totals in the three events, the round-weighted mean of the published side ratings agrees with the published map rating to within 0.01. The same holds for Swing. We therefore calculate each side separately, including overtime on that side, and combine by rounds played.

[performance.py](performance.py) computes per-round features for equipment advantage, output, deaths, trades, assists, multi-kills, saves and KAST. [openrating.py](openrating.py) adds squared terms, CT interactions and a piecewise-linear response to Swing with knots at −6, 0, 6 and 15 points. The knots are modeling choices. The ridge fit uses published side Swing during training and replay-derived Swing at inference. The intercept and all coefficients are in [openrating.json](openrating.json). The coefficients are correlated and should not be read as isolated rewards or official sub-rating weights.

The original probability lookup, exact equipment categories, component normalization and occasional manual adjustments remain unknown. Aggregate scoreboards cannot uniquely identify individual transfers. The published predictions and scripts make those gaps measurable.
