# Estimating HLTV Rating 3.0 from a map scoreboard

Open [calculator.html](calculator.html) locally to try the estimates. To repeat the fits, run `python scoreboard/fit.py` from the project root with NumPy and pandas installed. The script reads the local [maps.csv](maps.csv) snapshot. It needs no network access.

## What was measured

The snapshot contains 500 player-map rows from the 50 maps listed on [HLTV’s match statistics page](https://www.hltv.org/stats/matches) at collection on December 12, 2026. Matches took place December 10–11. The URL column identifies each original scoreboard. The parser selected both-sides totals for five players per team and used the sum of the map scores for rounds. No player names were used for fitting.

I reserved all eight Singapore Major maps in the snapshot for evaluation. This covers [FURIA vs Spirit](https://www.hltv.org/stats/matches/mapstatsid/246286/furia-vs-spirit), [Vitality vs 1win](https://www.hltv.org/stats/matches/mapstatsid/246275/vitality-vs-1win), [NAVI vs FUT](https://www.hltv.org/stats/matches/mapstatsid/246248/natus-vincere-vs-fut) and [NIP vs G2](https://www.hltv.org/stats/matches/mapstatsid/246239/ninjas-in-pyjamas-vs-g2). The last matchup contributes one map. Each linear regression used ordinary least squares on the other 420 rows from 17 matchups. No same-series rows were split across training and evaluation. I also rotated the excluded matchup across all 21 series, refitting each time.

| Inputs | Test MAE | Test RMSE | Within 0.10 | Leave-one-series-out MAE |
| --- | ---: | ---: | ---: | ---: |
| Kill and death rates | 0.1193 | 0.1471 | 43.75% | 0.1133 |
| Five basic stats | 0.0967 | 0.1264 | 57.50% | 0.0984 |
| Five plus Swing | 0.0517 | 0.0668 | 87.50% | 0.0563 |
| Extended | 0.0955 | 0.1256 | 65.00% | 0.0932 |
| Extended plus Swing | 0.0501 | 0.0647 | 90.00% | 0.0553 |

MAE is the average absolute difference from the published two-decimal score. RMSE gives more weight to large misses. The extended feature set adds assists, flash assists, traded deaths, opening kills, opening deaths and clutches won, all per round. Its modest gain is uncertain given four test matchups. The calculator uses the simpler fits.

## Empirical formulas

KPR and DPR are kills and deaths divided by rounds. MKPR is rounds with at least two kills divided by rounds. ADR is damage per round. KAST and Swing use percentage points, e.g. 75 and +2.5. Use standard scoreboard figures.

```text
With published Swing
0.4356464 + 0.4310387 KPR − 0.1634303 DPR + 0.0039400 ADR
          + 0.0023235 KAST + 0.0972438 MKPR + 0.0416106 Swing

Without Swing
0.3146165 + 0.6174906 KPR − 0.6318487 DPR + 0.0064540 ADR
          + 0.0036172 KAST + 0.3056574 MKPR
```

The six-input model had test R² of 0.946 and a worst miss of 0.180. On Mirage against FURIA, donk scored 0.57. The estimates were 0.59 with Swing and 0.50 without. The model without Swing needs a separate fit because other inputs partly predict Swing.

## Limits

These coefficients capture correlations between raw scoreboard columns and published results. They cannot identify the weights on HLTV’s internal normalized components. The same raw stats can come from different buys, trade windows and round states. The scoreboard supplies Swing, so the stronger estimate depends on part of the system being approximated. Predicting Swing from demo events and validating those predictions would be a separate experiment. Neither model has been validated against locally parsed stats, long-run event averages or different rating versions. Two days of play provide limited evidence of generalization.

See HLTV’s [original methodology](https://www.hltv.org/news/42485/introducing-rating-30), [weight changes](https://www.hltv.org/news/43047/rating-30-adjustments-go-live) and [2026 calibration update](https://www.hltv.org/news/45596/rating-30-receives-small-accuracy-improvements).

