# GOLA Journey Log: From NTAP Forensic Check to Final Recursive ML Rel/Off Engine

This file captures the research journey starting when GOLA was introduced as the reference document in the NTAP parquet phase, through the final weekly-detour optimization that produced the current locked research candidate.

The guiding question became:

> Can we convert the MFE that is clearly visible in ADX-blue campaigns into realized return, with Rel/Off as close to 1 as possible, while keeping SQN_down high enough?

---

## Stage 1 — NTAP forensic alignment with GOLA

Starting user question:

> “This is NTAP parquet. Sept 1 2017 to March 2018. Forget ML, if were to apply the same sizing to all adx blue streaks, what would be the metrics? MFE monthly realized/offered, MFE weekly realized/offered and daily realized/offered? What are the other metrics? Also refer gola. Does our code adhere to the basic discovery that we captured in GOLA?”

What we checked:

- Rebuilt NTAP from 1-minute real OHLC.
- Created monthly / weekly / daily real OHLC.
- Converted those bars to Heikin-Ashi for DMI/ADX regime logic.
- Used DMI length 14, ADX smoothing 5, DI threshold 20.
- Confirmed GOLA’s nested structure:
  - Monthly gave permission.
  - Weekly gave the campaign leg.
  - Daily gave internal thrust waves.
  - 5m developing-daily shadow gave early entries.

Key confirmation:

```text
Expected daily HA blue starts inside Sep 2017 → Feb 2018 weekly campaign:
2017-09-19
2017-10-20
2017-11-06
2017-11-16
2017-12-08
2018-01-03
```

Result:

```text
5m shadow-blue captured 6 / 6 expected daily HA blue starts.
```

Learning:

> The entry bridge works. The code is not missing the GOLA daily blue thrusts in the NTAP archetype.

---

## Stage 2 — NTAP Sep 2017 → Mar 2018 daily / weekly / monthly capture

We compared exits:

- 5m normal shadow-orange.
- Normal confirmed orange next-open.
- HA confirmed orange next-open.

Key NTAP daily wave result:

```text
Normal confirmed orange next-open:
Daily realized/offered ≈ 68.87%
AvgR ≈ 2.31R
PF ≈ 5.44
SQN_down ≈ 7.05

5m normal shadow-orange:
Daily realized/offered ≈ 43.11%
AvgR ≈ 1.56R
PF ≈ 6.67
SQN_down ≈ 9.76
```

Learning:

> Confirmed orange captures more MFE. Shadow-orange is more defensive and improves risk quality, but can exit too early.

Answer to the basic GOLA questions:

```text
Are we detecting the daily blue starts? Yes.
Are we entering early with 5m probe? Yes.
Are we in the trade at the peak? Mostly yes.
Is the exit converting enough MFE? Not yet.
```

---

## Stage 3 — Full NTAP history: equal-size daily-blue harvesting fails

We extended the test to the full NTAP parquet range:

```text
2000-01-03 to 2026-05-22
```

Coverage:

```text
Total NTAP daily HA bullish blue-ignition phases: 326
5m shadow-blue detected: 322 / 326 = 98.8%
Current engine eligible phases: 183
Current engine entered: 180 / 183
Strict GOLA monthly + weekly eligible phases: 80
Strict GOLA entered: 78 / 80
```

But performance was weak:

```text
Current engine, pure 5m normal shadow-orange:
Daily Rel/Off ≈ 11.8%
Weekly Rel/Off ≈ 7.6%
Monthly Rel/Off ≈ 8.4%
AvgR ≈ 0.25R
SQN_down ≈ 2.54
```

Strict GOLA monthly + weekly ON performed worse.

Learning:

> Strict monthly + weekly ON is too late/mature. Discard it as a blanket rule. The MFE is real, but equal-sizing every daily ADX-blue streak across all history is too noisy.

---

## Stage 4 — Peak-harvest lab

Problem statement:

> “Somewhere between first blue and first orange after blue, there exists a peak. If we can exit even at 80% of peak, we reap 80% of daily MFE.”

We tested causal peak-retention rules:

```text
If MFE reaches +8% or +10%, activate a peak-lock.
If price gives back below 75%, 80%, 85%, or 90% of peak-so-far, exit.
```

Best finding:

```text
Peak-lock arm +10%, retain 90%:
Daily FE10 Rel/Off ≈ 65%
Daily FE20 Rel/Off ≈ 52%
```

Learning:

> Peak-lock helps true FE waves. It does not solve the all-streak book because tiny/fake blue streaks pollute the sample.

---

## Stage 5 — Reintroducing the FE-quality ML core

User input:

> “Use features to differentiate between real FEs and tiny FEs and size the real ones to reap better results and downsize the tiny ones.”

We used the previous pre-fork ML idea:

```text
Tiny FE risk high → 0x or tiny
Normal/base → base or small
Real FE high → large
Monster FE high → very large
```

The feature family stayed causal:

- Range expansion at detection time.
- Close location at detection time.
- Volume pace.
- Shadow ADX / DI spread.
- 2H alignment.
- WaveTrend / RSI / OCC / CCI.
- Fuel and structure counts.

Key result:

```text
REL_MAX + shadow_orange_after_prev_bull_5m:
Daily Rel/Off ≈ 0.877 in earlier sandbox test
Daily FE10 Rel/Off > 2
AvgR ≈ 5.17R
PF ≈ 3.48
SQN_down ≈ 15.31
```

Learning:

> Capital allocation alpha is the key. If the model sizes real/monster FE waves aggressively and suppresses tiny streaks, daily Rel/Off can exceed 0.8.

---

## Stage 6 — Freezing daily booster candidates

We agreed to freeze:

```text
Candidate A — safer:
REL_HOT + shadow_orange_after_prev_bull_5m
Tiny = 0x, Normal = 0.25x, Real FE = 5x, Monster FE = 12x

Candidate B — aggressive:
REL_MAX + shadow_orange_after_prev_bull_5m
Tiny = 0x, Normal = 0x, Real FE = 6x, Monster FE = 15x

Watch candidate:
REL_MAX + shadow_bull_orange_5m
Tiny = 0x, Normal = 0x, Real FE = 6x, Monster FE = 15x
```

Expanded sandbox daily-booster result:

```text
Candidate A:
Daily Rel/Off ≈ 0.651
AvgR ≈ 3.30R
PF ≈ 2.81
SQN_down ≈ 13.23

Candidate B:
Daily Rel/Off ≈ 0.783
AvgR ≈ 3.95R
PF ≈ 2.91
SQN_down ≈ 12.98

Watch:
Daily Rel/Off ≈ 0.896
AvgR ≈ 4.73R
PF ≈ 3.20
SQN_down ≈ 14.05
```

Learning:

> Daily booster is back in serious territory. Weekly/monthly still need campaign core.

---

## Stage 7 — Completed-weekly campaign core fails

We tested:

```text
Completed weekly HA blue ignition
→ enter next trading-day open
→ exit on completed weekly normal orange
```

Result:

```text
Campaign core only Rel/Off ≈ 0.29 in pooled setting.
Core + booster improved monthly but did not solve weekly.
```

Learning:

> Completed weekly confirmation is too late. We need weekly birth, not weekly confirmation.

---

## Stage 8 — True recursive GOLA campaign core

We implemented:

```text
Monthly permission
+ prior weekly not already ON
+ daily shadow-blue lead in same week
+ developing weekly HA shadow-blue / TBC evidence
→ campaign core entry
```

Result with strict weekly-shadow core:

```text
Daily Rel/Off: close enough
Monthly Rel/Off: close enough
Weekly Rel/Off: stuck around 0.44–0.47
```

Learning:

> The clean weekly-shadow core works but is too selective/late. It does not harvest enough weekly MFE.

---

## Stage 9 — Rejected hindsight diagnostic

We tested an oracle-like diagnostic:

```text
First daily-blue lead inside a completed weekly phase
→ open campaign core
→ hold until weekly phase fades
```

This produced spectacular numbers:

```text
Weekly Rel/Off ≈ 1.64
Monthly Rel/Off ≈ 1.00
SQN_down > 40
```

But it was rejected because it used completed weekly phase membership.

Learning:

> If we can causally identify the first daily-blue lead inside a true weekly campaign, weekly/monthly Rel/Off can explode. The MFE is there. The missing piece is causal weekly-birth detection.

---

## Stage 10 — Weekly detour: can sizing compensate for late weekly-shadow confirmation?

We tried increasing campaign-core size while preserving daily/monthly.

Result:

```text
Weekly Rel/Off stayed around 0.45–0.47.
Monthly improved, but weekly did not.
```

Learning:

> Sizing cannot fix a late/low-coverage weekly entry. Weekly needs earlier causal birth detection.

---

## Stage 11 — Weekly detour with intraday developing-weekly shadow

User hypothesis:

> “How about if we use the same 30m/1h shadow like the 5m in daily case to enter weekly birth early?”

We tested:

```text
Monthly permission ON
+ prior weekly not mature/ON
+ daily shadow-blue lead appears in the week
+ developing weekly HA shadow sampled at 5m / 15m / 30m / 60m
+ weekly birth evidence appears
→ enter campaign core on next real 1-minute open
```

Trigger grades:

```text
PDI20: weekly shadow +DI > -DI and +DI > 20
SLOPE: weekly shadow +DI > -DI and ADX rising
B1_OR_SLOPE: either B1-like participation or ADX slope improvement
BLUEIGN: strict weekly shadow blue ignition
```

Key weekly-improvement result:

```text
Candidate B + weekly_detour_15m_B1_OR_SLOPE__normal_orange + core_mult 15x:
Daily Rel/Off = 0.783
Weekly Rel/Off = 0.689
Monthly Rel/Off = 1.703
AvgR = 5.48R
PF = 3.05
SQN_down = 15.30
```

Best overall / portfolio result:

```text
Watch + weekly_detour_60m_PDI20__normal_orange + core_mult 15x:
Daily Rel/Off = 0.896
Weekly Rel/Off = 0.565
Monthly Rel/Off = 2.328
AvgR = 10.01R
PF = 3.78
SQN_down = 18.97
MaxDD_R = 291.59R
Calmar_R = 20.26
Sharpe = 2.71
Sortino = 18.97
```

Learning:

> Daily lead alone is early but noisy. Strict weekly-shadow confirmation is clean but late/selective. Daily lead + developing-weekly B1/slope/PDI20 evidence is the working middle ground.

---

## Final locked research state

Final selected research candidate:

```text
Daily booster:
Watch = REL_MAX + shadow_bull_orange_5m

Weekly detour campaign core:
weekly_detour_60m_PDI20__normal_orange
core_mult = 15x
```

Final metrics:

```text
Daily Rel/Off   = 0.896
Weekly Rel/Off  = 0.565
Monthly Rel/Off = 2.328
AvgR            = 10.01R
PF              = 3.78
SQN_down        = 18.97
MaxDD_R         = 291.59R
Calmar_R        = 20.26
Sharpe          = 2.71
Sortino         = 18.97
```

Secondary weekly-improvement candidate:

```text
Candidate B = REL_MAX + shadow_orange_after_prev_bull_5m
weekly_detour_15m_B1_OR_SLOPE__normal_orange
core_mult = 15x
```

Metrics:

```text
Daily Rel/Off   = 0.783
Weekly Rel/Off  = 0.689
Monthly Rel/Off = 1.703
AvgR            = 5.48R
PF              = 3.05
SQN_down        = 15.30
```

---

## The final conceptual achievement

We ended with a two-book engine:

```text
Book 1: ML-sized Daily Booster
5m developing daily HA shadow-blue entry
→ FE-quality ML sizing
→ shadow-orange / bull-orange daily exit

Book 2: Recursive Weekly Campaign Core
Monthly permission
+ daily blue lead
+ developing weekly shadow birth evidence
→ campaign core entry
→ weekly normal-orange exit
```

Primary objective achieved for the selected research candidate:

```text
Maximize sized Rel/Off while keeping SQN_down high enough.
```

Daily and monthly objectives are strong. Weekly is materially improved but remains the next frontier if the target is true weekly Rel/Off near 0.8.
