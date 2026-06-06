# GOLA Recursive ML Rel/Off Engine — Quant Ready Reckoner

## 1. What this project achieved

This research converted a visual / discretionary observation into a measurable, no-lookahead trading architecture.

The starting observation was simple:

```text
During strong stock campaigns, the real money often appears inside nested ADX-blue expansions:
monthly permission → weekly campaign → daily thrust waves.
```

The final architecture uses:

```text
Daily Booster:
find and size daily thrust waves.

Weekly Campaign Core:
catch and hold campaign exposure when weekly birth appears.
```

The final selected research candidate achieved:

| Metric | Value |
|---|---:|
| Daily Rel/Off | 0.896 |
| Weekly Rel/Off | 0.565 |
| Monthly Rel/Off | 2.328 |
| AvgR | 10.01R |
| PF | 3.78 |
| SQN_down | 18.97 |
| MaxDD_R | 291.59R |
| Calmar_R | 20.26 |
| Sharpe | 2.71 |
| Sortino | 18.97 |

## 2. Core concepts

### Rel/Off

Rel/Off means:

```text
realized return / offered MFE
```

If a trade had +10% offered MFE and we realized +8%, Rel/Off = 0.8.

If sizing alpha is used, sized Rel/Off can exceed 1. That is acceptable in this framework because capital allocation is part of the edge.

### Daily Booster

The Daily Booster is the tactical engine.

It enters when a developing daily HA ADX-blue ignition appears intraday.

```text
5m developing daily HA shadow-blue
→ enter next real 1-minute open
```

It is not a 5m strategy. The 5m chart is only the execution lens. The alpha unit is daily.

### Weekly Campaign Core

The Weekly Core is the campaign exposure engine.

It enters when weekly birth evidence appears before completed weekly confirmation.

```text
monthly permission
+ prior weekly not already mature
+ daily shadow-blue lead
+ developing weekly shadow evidence
→ campaign core entry
```

## 3. Final frozen daily booster candidates

### Candidate A — safer

```text
REL_HOT + shadow_orange_after_prev_bull_5m
Tiny = 0x
Normal = 0.25x
Real FE = 5x
Monster FE = 12x
```

### Candidate B — aggressive

```text
REL_MAX + shadow_orange_after_prev_bull_5m
Tiny = 0x
Normal = 0x
Real FE = 6x
Monster FE = 15x
```

### Watch candidate — final selected portfolio version

```text
REL_MAX + shadow_bull_orange_5m
Tiny = 0x
Normal = 0x
Real FE = 6x
Monster FE = 15x
```

## 4. Final weekly campaign-core candidates

### Portfolio/monthly optimized

```text
weekly_detour_60m_PDI20__normal_orange
core_mult = 15x
```

Meaning:

```text
monthly permission is ON
prior weekly is not already ON/mature
daily blue lead exists this week
developing weekly shadow sampled at 60m shows +DI > -DI and +DI > 20
enter weekly campaign core
exit on weekly normal-orange
```

### Weekly-improvement optimized

```text
weekly_detour_15m_B1_OR_SLOPE__normal_orange
core_mult = 15x
```

Meaning:

```text
daily lead exists
15m developing weekly shadow shows either B1-like participation or ADX slope improvement
enter weekly campaign core
exit on weekly normal-orange
```

## 5. No-lookahead guardrails

The final research avoids the key leaks that were identified earlier:

```text
No completed daily-blue gate before intraday entry.
No completed weekly phase membership to choose the first daily lead.
No same-day orange-open exit.
No ML training inside deployment scoring.
No completed entry-day features in the FE-quality model.
```

## 6. What failed and why

### Strict monthly + weekly ON

Failed because it was too late/mature.

### Equal-size all daily blue streaks

Failed because tiny/fake blue streaks polluted the book.

### Completed weekly core

Failed because completed weekly confirmation entered too late.

### Sizing late weekly core

Improved monthly, but did not fix weekly. The entry itself was still late.

### Hindsight first-daily-lead core

Produced spectacular results but was rejected because it used completed weekly phase membership.

## 7. Why the final version works better

The final version combines three ideas:

```text
1. Daily booster catches thrust waves.
2. ML sizing allocates capital only to high-FE probability waves.
3. Weekly detour core catches weekly birth earlier than completed weekly confirmation.
```

The key insight was:

```text
Daily lead alone is early but noisy.
Strict weekly shadow is clean but late.
Daily lead + developing weekly B1/slope/PDI20 evidence is the middle ground.
```

## 8. How to read the final metrics

High Daily Rel/Off means the daily booster is harvesting offered daily MFE well.

High Monthly Rel/Off means the combined book captures the larger trend path well, partly through sizing alpha.

Weekly Rel/Off is improved but still not fully solved. The best weekly-improvement candidate reached ~0.689, while the final selected portfolio version reached ~0.565.

## 9. Practical next validation

The next validation should run this exact frozen logic on:

```text
1. A curated liquid momentum universe.
2. A broader OOS symbol set.
3. Time-split validation.
4. Local 3k/7k ticker universe after the ML brain is trained.
```

The most important thing is to keep the no-lookahead contract intact.
