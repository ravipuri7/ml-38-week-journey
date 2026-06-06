# UNDERSTANDING OF PACKAGE — GOLA Recursive ML Rel/Off

This file summarises the uploaded `gola_recursive_ml_reloff_final_packet`, what
each file does, the run order, the config it needs, the frozen candidate
definitions, what had to be patched for a local large-universe run, and what
must NOT be changed.

---

## 0. The single most important finding

**The packet cannot run as shipped.** Every orchestration script imports a core
engine module via:

```python
spec = importlib.util.spec_from_file_location(
    'runner', '/mnt/data/prefork_shadow_orange_no_lookahead_one_stop_ALL_VARIANTS.py')
```

That core module — which holds *all* the primitives (`standardize_raw`, `daily`,
`heikin`, `dmi`, `gate`, `resample`, `enrich_tf`, `shadow_day`, constants
`DMI_LEN/ADX_LEN/START/WARM`) — **was not included in the zip**. Additionally:

- `03_train_oof_ml_and_score_daily_booster.py` reads a pre-existing sandbox CSV
  (`shadow_orange_entry_ml_sandbox_fast_outputs/ALL_shadow_orange_entry_ml_trades.csv`)
  that is also not in the packet.
- The packet's `02_extract_daily_booster_events.py` does **not** emit the
  `shadow_bull_orange_5m` exit that the *primary/Watch* candidate requires.

**Resolution (no guessing required):** two packet files are fully self-contained
and define every primitive inline and identically —
`01_large_universe_entry_ml_trainer.py` and
`reference_selected_universe_runner_frozen_ml.py`. The missing engine has been
reconstructed *verbatim* from those into
`src_current/gola_core_engine.py`. This reproduces the documented engine rather
than re-inventing the strategy.

---

## 1. Files in the packet and what each does

| File | Role |
|---|---|
| `code/01_large_universe_entry_ml_trainer.py` | **Self-contained.** Full daily-booster extraction + entry-ML train (symbol-holdout VALIDATION + ALL-symbol FINAL) + frozen-model save. Source of the canonical engine primitives. |
| `code/reference_selected_universe_runner_frozen_ml.py` | **Self-contained.** Frozen deployment scorer: loads saved joblib brain, NO training, scores trades. Source of robust parquet discovery + `load_frozen_brain`/`score_with_frozen_ml`. |
| `code/02_extract_daily_booster_events.py` | Daily-booster event/trade extraction (per-symbol). Imports the missing core module. |
| `code/03_train_oof_ml_and_score_daily_booster.py` | Research OOF (GroupKFold by symbol) ML train/score + size presets + bucket quality. Reads a missing sandbox CSV. |
| `code/04_weekly_detour_intraday_shadow_core.py` | Weekly-detour campaign core: developing-weekly shadow at 5/15/30/60m, grades PDI20/SLOPE/B1_OR_SLOPE/BLUEIGN; builds weekly/monthly phase defs; combines with daily booster into a grid. Imports the missing core module. |
| `code/05_combine_weekly_detour_with_daily_booster.py` | Loads per-symbol core parts + daily events, computes the candidate × core_policy × core_mult grid with phase Rel/Off + guardrails. |
| `code/reference_combine_gola_core_booster_v2.py`, `reference_true_weekly_shadow_core_v5.py` | Earlier reference variants of the core/combine. |
| `code/config_template.json` | Path + candidate config template (Windows paths). |
| `code/RUN_ORDER.md` | The intended 4-step run order. |
| `docs/03_Final_Frozen_Spec.md`, `docs/01_Quant_Ready_Reckoner.md`, `docs/02_No_Lookahead_Audit.md`, `docs/00_GOLA_Journey_Verbatim_Capture.md` | Frozen metrics, concepts, no-lookahead notes, research journey. |
| `FREEZE_MANIFEST.json` | Frozen candidate definitions + reference metrics. |
| `outputs/*.csv`, `outputs/WEEKLY_DETOUR_REPORT.md` | Frozen research result tables. |

---

## 2. Exact expected run order

1. **Daily booster extraction** (`02` logic) — developing daily HA shadow-blue
   entries, next-1min-open entry, four exit rules, all risk/strategy variants.
2. **FE-quality ML sizing** (`03`/`01` logic) — OOF research (GroupKFold by
   symbol) + frozen FINAL model on all symbols. Buckets: Tiny / Normal / Real FE
   / Monster FE. Size presets incl. `REL_HOT`, `REL_MAX`.
3. **Weekly detour core** (`04` logic) — monthly permission + prior weekly not
   already ON + daily blue lead + developing-weekly shadow grade → core entry,
   weekly normal-orange exit.
4. **Combine + rank** (`05` logic) — daily booster + weekly core; phase-based
   Daily/Weekly/Monthly Rel/Off; objective + guardrails.

The local runner `runners/run_gola_large_universe.py` performs all four stages.

---

## 3. Config variables required

`PARQUET_DIR`, `OUTPUT_ROOT`, (`MODEL_DIR` for frozen scoring), candidate
selection (`daily_size_mode`, `daily_exit_rule`, `weekly_core_policy`,
`core_mult`), engine constants (`DMI_LEN=14`, `ADX_LEN=5`, `DI_THRESH=20`,
`SAMPLE_MIN=5`, `MAX_SCAN_DAYS=180`), window (`ENGINE_START`, `WARMUP`),
slice (`START_INDEX`, `END_INDEX`), `SESSION` (rth/all), `SORT` (name/size_desc).
See `configs/config_local.json`.

---

## 4. Current frozen candidate definitions

| Candidate | Daily booster | Weekly core | core_mult |
|---|---|---|---:|
| **Primary (Watch)** | `REL_MAX` + `shadow_bull_orange_5m` | `weekly_detour_60m_PDI20__normal_orange` | 15 |
| **Weekly improvement (B)** | `REL_MAX` + `shadow_orange_after_prev_bull_5m` | `weekly_detour_15m_B1_OR_SLOPE__normal_orange` | 15 |
| **Safer daily (A)** | `REL_HOT` + `shadow_orange_after_prev_bull_5m` | (paired with 60m PDI20 core) | 15 |

Size curves: Candidate A `Tiny 0 / Normal 0.25 / Real 5 / Monster 12`;
Candidate B & Watch `Tiny 0 / Normal 0 / Real 6 / Monster 15`.

Reference metrics (primary): Daily 0.896, Weekly 0.565, Monthly 2.328,
AvgR 10.01, PF 3.78, SQN_down 18.97, MaxDD_R 291.59, Calmar 20.26, Sharpe 2.71,
Sortino 18.97.

---

## 5. What needed patching for the local parquet universe

1. **Reconstruct the missing core module** → `src_current/gola_core_engine.py`
   (verbatim from `01` + the frozen reference). Repointed `02`/`04` imports to it
   (`patches/patched_*`).
2. **Single CLI entrypoint** `runners/run_gola_large_universe.py`: deterministic
   discovery + `name`/`size_desc` sort + `[start:end]` slice + manifest, schema
   audit, per-ticker checkpoint/resume, logging, all metrics/reports — replacing
   the hardcoded `/mnt/data/{sym}.parquet` per-symbol CLIs.
3. **`standardize_raw` extended** to also accept short OHLCV names (`o/h/l/c/v`)
   so the engine matches the robust audit reader. (Canonical handled only
   `open/Open`.)
4. **Weekly core daily-lead source**: `04` read leads from a hardcoded
   `/mnt/data` daily-events CSV. The runner instead supplies the in-memory daily
   booster base-event timestamps per symbol (`engine.weekly_core_for_symbol`).
5. **ML self-contained**: research OOF + frozen artifacts + frozen-only scoring
   pass, with no dependency on the missing sandbox CSV.

All patches are documented in `CHANGELOG_LOCAL.md`; originals are untouched in
`archive_original/`.

---

## 6. What MUST NOT be changed

- The no-lookahead contract: developing-shadow only, next-1min-open entries,
  detection-time ML features, OOF by symbol, no completed-weekly-membership
  entry selection, no same-day completed-orange exits. (See
  `NO_LOOKAHEAD_AUDIT_LOCAL_RUN.md`.)
- Indicator constants `DMI_LEN=14`, `ADX_LEN=5`, `DI_THRESH=20`.
- The HA/DMI/`gate`/`shadow_day` formulas (kept verbatim).
- The frozen candidate definitions and size curves.
- The daily booster must stay fixed while the weekly detour is evaluated.
