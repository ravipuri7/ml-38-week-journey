# CHANGELOG_LOCAL

Local, non-Git change log (manual versioning). Originals preserved untouched in
`archive_original/`.

## iter_001 — initial large-universe scaffold + reconstructed engine

**Why:** the uploaded packet imports a core module
(`/mnt/data/prefork_..._ALL_VARIANTS.py`) that was not shipped, so nothing runs.

**Changes**
- `src_current/gola_core_engine.py` — NEW. Reconstructed core engine, lifted
  verbatim from the self-contained `01_large_universe_entry_ml_trainer.py` and
  `reference_selected_universe_runner_frozen_ml.py`. Adds:
  - weekly-detour core ported verbatim from `04` as
    `weekly_core_for_symbol(path, daily_entry_ts)` (daily lead supplied by caller
    instead of a hardcoded `/mnt/data` CSV);
  - `perf_rets` (from `04`), `configure()`/`snapshot()` for constants/session.
  - **PATCH**: `standardize_raw` extended to also accept short OHLCV column names
    `o/h/l/c/v` (canonical handled only `open/Open`). Before: such files raised
    `missing [...] columns`. After: they standardise correctly.
- `tools/parquet_reader.py` — NEW. Deterministic discovery (`name`/`size_desc`),
  schema-tolerant audit with OHLC validation, dup/neg-vol counts, skip reasons.
- `tools/ml_runner.py` — NEW. Research OOF (GroupKFold by symbol) + frozen
  artifact save + frozen-only scoring pass. Emits all required ml_* outputs.
- `tools/metrics.py` — NEW. Combined-book position log + all required metric
  CSVs (overall/ticker/year/month/book/candidate/ml_bucket/entry_type) + equity
  & drawdown curves + trade logs + phase-based Daily/Weekly/Monthly Rel/Off
  (packet definition).
- `runners/run_gola_large_universe.py` — NEW. Single CLI entrypoint; all modes
  (schema_audit_only / daily_booster_only / ml_train_only / weekly_core_only /
  combine_only / full) and candidates (primary / weekly_improvement /
  safer_daily / all); resumable per-ticker cache; logging; manifests;
  reference comparison; RUN_SUMMARY.
- `patches/patched_02_*.py`, `patches/patched_04_*.py` — original orchestration
  scripts with the `/mnt/data` import repointed to the shared engine. Kept for
  fidelity; superseded by the runner.
- `configs/config_local.json`, `requirements_local.txt`, docs.

**Behaviour before/after**
- Before: `ModuleNotFoundError`/`FileNotFoundError` on the missing core module;
  no run possible.
- After: full pipeline runs; smoke-tested on 3 synthetic parquets (schema audit,
  daily booster, OOF ML, frozen scoring, weekly core, combine, metrics, reports
  all produced); resume verified (per-ticker 22s → 0.02s from cache).

**Outputs changed:** N/A (no prior local outputs). 

**Known issues / caveats**
- Numbers are a faithful reconstruction, not a bit-exact replay of the original
  sandbox (the exact original module is unavailable).
- `--workers` is accepted; current per-ticker loop is sequential (resumable
  cache makes large runs restart-safe). Parallelism can be enabled later via
  joblib over the per-ticker step without touching the engine.
- Smoke-test metrics are inflated/meaningless by construction (synthetic regime
  data + 15× sizing); they validate plumbing only.
