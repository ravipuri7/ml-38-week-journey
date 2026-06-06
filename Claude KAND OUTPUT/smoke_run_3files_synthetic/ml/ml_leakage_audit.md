# ML Leakage Audit

## Features (causal / detection-time only)
- All features are computed from the developing daily HA shadow state at the
  detection minute (range expansion so-far, close location so-far, volume pace
  so-far, shadow ADX/DI, prior-completed 2h alignment, prior-day ATR/range/gap).
- No feature uses the trade outcome, the realized exit, the offered MFE, the
  campaign future, or any bar after the detection timestamp.

## Labels (future outcome used for LABEL CREATION ONLY)
- tiny/real/monster labels are derived from offered_mfe_pct (a future quantity).
- This is legitimate for supervised label construction. The future quantity is
  NEVER added to the feature matrix X.

## Train/test separation
- Research path: GroupKFold by SYMBOL. A symbol is never in both train and test
  of the same fold. Out-of-fold predictions only.
- Bucket thresholds in each fold are computed from TRAIN-fold predictions only,
  then applied to the held-out fold. Validation/test data is not used to pick
  thresholds and then reported as clean.
- Deployment path: final models trained on all base events, persisted, then a
  separate frozen-only scoring pass with no training.

## Known caveats
- offered_mfe_pct is measured to the confirmed-orange next-open fallback window,
  which is itself causal (the orange must complete before the exit open).
- On tiny universes OOF is skipped (documented in ml_oos_report.md); only the
  frozen path runs and its in-sample fit must not be read as OOS.
