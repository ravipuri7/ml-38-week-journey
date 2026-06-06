# Run Order

This is the practical execution sequence for reproducing the final research candidate.

## 1. Daily booster event extraction

Use `02_extract_daily_booster_events.py` to create the daily shadow-blue event set.

Core rule:

```text
5m developing daily HA shadow-blue entry
```

## 2. FE-quality ML sizing

Use `03_train_oof_ml_and_score_daily_booster.py` for sandbox/research or `01_large_universe_entry_ml_trainer.py` for local frozen-model training.

Frozen candidate sizing curves:

```text
Candidate A / REL_HOT:
Tiny = 0x, Normal = 0.25x, Real FE = 5x, Monster FE = 12x

Candidate B / REL_MAX:
Tiny = 0x, Normal = 0x, Real FE = 6x, Monster FE = 15x

Watch / REL_MAX + bull-orange exit:
Tiny = 0x, Normal = 0x, Real FE = 6x, Monster FE = 15x
```

## 3. Weekly campaign core detour

Use `04_weekly_detour_intraday_shadow_core.py`.

Core rule family:

```text
Monthly permission ON
+ prior weekly not mature/ON
+ daily shadow-blue lead appears in the week
+ developing weekly HA shadow sampled intraday
+ weekly birth evidence appears
=> enter campaign core on next real 1-minute open
```

Final selected core:

```text
weekly_detour_60m_PDI20__normal_orange
core_mult = 15x
```

Weekly-improvement alternative:

```text
weekly_detour_15m_B1_OR_SLOPE__normal_orange
core_mult = 15x
```

## 4. Combine and rank

Use `05_combine_weekly_detour_with_daily_booster.py` to combine daily booster and campaign core.

Primary objective:

```text
maximize sized Rel/Off
while keeping SQN_down high enough
and preserving daily/monthly performance
```
