# NO-LOOKAHEAD AUDIT — Local Large-Universe Run

How the local runner preserves the no-lookahead contract end to end. Section
letters map to section 6 of the brief.

## A. Daily booster
- Entry uses the **developing daily HA shadow** only. `shadow_day(use_ha=True)`
  builds the day's candle from **day-so-far** cumulative OHLC
  (`high.cummax()`, `low.cummin()`, current close) sampled every `SAMPLE_MIN`
  minutes, and computes shadow DMI/ADX from the **prior completed** daily HA
  state (`prev`, `prev2`) and prior Wilder RMA running values
  (`trur_rma/plusDM_rma/minusDM_rma`). The committed daily series is never
  mutated intraday.
- The blue-ignition detection (`blue_ign`) compares the developing shadow ADX to
  the prior completed ADX trough — no completed daily blue is used to enter.
- Entry price/time = **next real 1-minute open after the detection timestamp**
  (`next_open_idx(..., side='right')`).

## B. Weekly core
- Uses the **developing weekly HA shadow** only. `weekly_shadow_values` builds
  the week candle from **week-to-date** cumulative OHLC and computes shadow
  DMI/ADX from the **prior completed** weekly HA state + prior RMA running
  values. No completed weekly phase membership is used to decide entries.
- Eligibility requires the **prior** week's `tbc_gate` to be OFF (anti-late /
  birth guard) and monthly `tbc_gate` ON as of the **week start** — both read
  from completed bars strictly before the developing week.
- The daily "lead" that opens the detour is the daily-booster entry timestamp,
  itself a causal next-open event; the first lead in the week is used only to
  gate *when sampling starts*, never with knowledge of the week's completion.
- Entry = next real 1-minute open after the weekly shadow trigger.

## C. ML
- **Features are detection-time only** (range/close-location/volume-pace
  so-far, shadow ADX/DI at detection, prior-completed 2h alignment, prior-day
  ATR/range/gap). The future MFE is used **only** to build train labels
  (tiny/real/monster) and is never placed in the feature matrix `X`.
- **Research** path: `GroupKFold` by **symbol** → out-of-fold predictions only;
  a symbol never appears in both train and test of a fold.
- Per-fold bucket **thresholds are computed from train-fold predictions only**
  and then applied to the held-out fold. We do not tune on the held-out fold and
  then report it as clean.
- **Deployment** path is separate: final models trained on all base events,
  persisted to `ml_model_artifacts/`, then a frozen-only scoring pass with **no
  training** (`_load_frozen` → `_score_with_frozen`).
- No full-sample future statistics are used to normalise features.

## D. Exits
- Shadow-orange exits (`orange_any`, `orange_bull`, `orange_after_prev_bull`)
  are evaluated on the **developing normal-daily shadow** at each intraday
  sample, then executed on the **next 1-minute open** after detection. No
  same-day completed orange is assumed before the day completes.
- The `confirmed_orange_next_open` fallback exits on the open of the trading day
  **after** a completed daily orange-ignition bar — the orange completes before
  the exit open.

## E. Explicitly banned items — confirmed absent
- ❌ completed weekly phase membership for entry selection — not used.
- ❌ hindsight "first daily lead inside a completed weekly phase" — the rejected
  Stage-9 diagnostic is **not** part of the counted engine.
- ❌ peeking at MFE to decide entry/exit — MFE is an *outcome* (label/metric)
  only; entries/exits never read it.
- ❌ tuning on validation and reporting it as OOS — thresholds come from train
  folds; deployment scoring does no training.
- ❌ silently dropping bad tickers — every skip is recorded with a reason in
  `logs/skipped_files.csv` and `schema_audit/SCHEMA_AUDIT.csv`.

## Residual cautions
- `offered_mfe_pct` is measured to the confirmed-orange next-open fallback
  window. This is causal (orange completes first) but is the metric's horizon
  definition, documented here.
- On very small slices the GroupKFold OOF is skipped (logged in
  `ml/ml_oos_report.md`); only the frozen in-sample fit runs and must not be read
  as OOS until the universe is wide enough.
