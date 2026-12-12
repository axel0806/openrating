# Round Swing and KAST, version 4

[Per-player estimates](fourth.csv) · [Win probabilities](refined.csv) · [KAST audit](kast_audit.csv) · [Run the scorer](README.md#analyze-a-demo)

The most useful new finding is that **a second death to the same opponent changes the cost of the first death**. The first player can recover some Swing even when their teammate fails to get the return kill. The exact amount remains uncertain.

## How to read the evidence

HLTV [describes a win-probability change and failed trades](https://www.hltv.org/news/42485/introducing-rating-30), [the revised credit rules](https://www.hltv.org/news/43047/rating-30-adjustments-go-live) and [the bomb timer and map fallback](https://www.hltv.org/news/45596/rating-30-receives-small-accuracy-improvements). All coefficients and lookup values here are our estimates.

The [previous study](RESEARCH.md) froze version 3 before evaluating Rio. We then investigated the errors. Version 4 fits coefficients on the same 179 Cologne and Astana maps, using 3,580 side scores. We looked at Rio while comparing variants. The following results are retrospective. An independent test would need a new tournament.

## Working formula

For each scored kill, estimate the chance that T wins immediately before and after the kill. The state includes the map, both sides' starting equipment tiers, players remaining and whether the bomb is planted. For a T kill take the increase. For a CT kill take the decrease. If the gain is negative, assign zero. The victim takes the loss.

A player's map Swing is 100 times their signed probability transfers summed over the map, divided by rounds played. This is measured in percentage points per round. See [the ledger](fourth.py) for the full implementation.

### Failed trades

Suppose one player kills teammates A and B in quick succession. The first elimination moves the team's chances by 20 points and the second by 10. Our estimate moves **5.6 points** of cost from A to B. Their losses become 14.4 and 15.6. The team still loses 30 points.

```text
refund to A = q × (0.24 × first loss + 0.08 × second loss)
extra cost to B = refund to A
q = clamp(6 − seconds between deaths, 0, 1)
```

For a longer chain we pair consecutive deaths to the same opponent. The timing weight averages over the possible second boundaries described below. The weights come from a [two-variable fit](benchmark.py) to the residual side scores, with the original win probabilities held fixed. The fitted coefficients were 0.24436 and 0.07568. We rounded before updating the win probabilities.

### Other transfers

- Start with all credit on the finisher. Share 60% in proportion to enemy damage, including the finisher's own share. A recorded flash assist gets 10% from the finisher.
- On a successful trade the damage pool falls to 36% and 40% goes to the teammate who died. Interpolate using q. When multiple deaths qualify, share the trade credit between the earliest and most recent eligible deaths. KAST uses a separate binary rule.
- At a plant, split the increase among earlier T contributors in proportion to their gains. Charge CT players in proportion to earlier death losses before refunds. An empty pool falls back to equal shares on that side.
- At round end, [split residual credit](swing.py) across the clutch winner, positive contributors, defuser and surviving winners with weights 1, 2, 1 and 1. Omit empty groups and clear earlier contributions at the plant. Surviving losers share the debit. Friendly kills have their own penalty.
- Exit kills count toward scoreboard statistics. Swing stops at round end or when the estimated defuse deadline passes. The archived tables lack the active defuse flag available to the local parser. The model also treats the last T death as decisive after a plant. Both choices can cause large errors.

### Estimating the odds

[Refinement](refine.py) perturbs each live probability and rescores the round to measure how much each player's balance changes. A regularized least-squares fit then adjusts log odds by map, player counts and plant status. It shares the adjustment across all nine equipment combinations. Each side error in total probability gets weight inversely proportional to the number of rounds in the squared loss. The damping parameter is 10. The resulting 3,150 probabilities pass the single-kill ordering checks without clipping.

HLTV can fall back to global statistics for a whole round. We [tested](fallback.csv) switching to the seven-map mean when any live state had fewer than a specified number of development observations. Using the mean only for unseen states reduced Rio mean absolute error from 0.5584 to 0.5562. Always using the mean raised it to 0.5811. We kept the map-specific estimate because our sample counts cannot establish HLTV's threshold.

## How close is it?

The 700 Rio player-map scores cover 1,427 rounds in 30 series. Each row in [the results](fourth.csv) links to the match. The estimates use replay events alone at scoring time.

| Swing model | Mean absolute error in pp | Root mean square error in pp | R² |
| --- | ---: | ---: | ---: |
| Previous release | 0.660 | 0.853 | 0.9687 |
| New transfers, original odds | 0.573 | 0.750 | 0.9758 |
| Refined odds, failed trade adjustment disabled | 0.673 | 0.862 | 0.9680 |
| Full version 4 | 0.558 | 0.733 | 0.9768 |

Of 700 estimates, 2 were within 0.005 points, 377 within 0.5, 599 within 1 and 693 within 2. The largest miss was 4.22 points for [rentu on Overpass](https://www.hltv.org/matches/2393232/red-canids-vs-spirit-iem-rio-2026). Rating uses the previous regression with the new Swing and KAST inputs. Its mean absolute error was 0.0400, with 665 of 700 within 0.10.

[Benchmark code](benchmark.py) resamples the 30 series with replacement 20,000 times, preserving all maps and players in a series. The 99% percentile interval for Swing R² was **0.9696 to 0.9823**. The interval for mean absolute error was 0.508 to 0.617 points. With the refined probabilities fixed, the failed trade adjustment reduced mean absolute error by 0.115 points, with a paired interval of 0.082 to 0.153. These intervals describe variation among the sampled series. They do not account for model selection, repeated teams across series or changes in HLTV's scoring system.

**Exact recovery remains unresolved.** Even across all 249 maps, 1,190 of the 3,150 modeled states never occur and 412 occur only once. Changing the lookup value of an unseen state can leave every observed score unchanged. Aggregate scores also hide how transfers were split inside each round. A high R² cannot establish a probability that the hidden formula is correct.

## Why KAST can be below 100%

A round counts once if a player kills, assists, survives or gets traded. Dying without any of the other three leaves the round uncredited. Qualifying in 16 of 20 rounds gives 80% even with several multi-kills. We reconstruct displayed KAST. Rating 3.0 separately uses an [economy-adjusted version](https://www.hltv.org/news/43047/rating-30-adjustments-go-live).

[The counter](kast.py) uses recorded non-flash assists, includes exit kills, ignores deaths tagged as world events and credits the earliest eligible teammate for a return kill. These are empirical choices for this dataset. A team kill can still carry a recorded enemy assist. A self-inflicted death cannot earn that assist in this model.

A whole-second clock gives a plausible explanation for trade disagreements. For each offset from 0 through 63 ticks, compare the two integer timestamps at 64 ticks per second.

```text
second(tick) = floor((tick + offset) / 64)
eligible = second(return kill) − second(death) ≤ 5
```

At 5.5 seconds, exactly 32 offsets allow the trade. Apply one offset throughout the map. The local scorer selects the most frequent qualifying round count for each player, breaking ties upward. It shows the full range if the count changes. Side estimates and whole-map estimates are calculated separately.

- **Prediction from the replay alone** matched 2,420 of 2,490 published map counts. Each of the 70 misses was one round. On Rio the match count improved from 671 to 680 out of 700. The [player audit](kast_audit.csv) shows each estimate and its timing range.
- **Checking consistency with known results** found at least one shared offset per map that explained all 20 side totals simultaneously, covering 4,980 side scores. The [number of possible offsets](clock_counts.csv) ranged from 4 to 64 per map, with a median of 51. The diagnostic uses published scores to rule offsets out. It cannot tell us the true clock origin. No such information is passed to the scorer.
