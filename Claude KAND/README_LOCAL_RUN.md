# GOLA Large-Universe Runner — Local Run Guide

This is the runnable, patched version of the GOLA Recursive ML Rel/Off engine,
wrapped for a wide local US 1-minute parquet universe.

> **Read first:** `UNDERSTANDING_OF_PACKAGE.md` (what the packet is + why the
> engine had to be reconstructed), `NO_LOOKAHEAD_AUDIT_LOCAL_RUN.md`,
> `CHANGELOG_LOCAL.md`.

## Layout

```
Claude KAND/
  archive_original/   # untouched uploaded packet
  src_current/        # gola_core_engine.py  (reconstructed shared engine)
  tools/              # parquet_reader.py, ml_runner.py, metrics.py
  runners/            # run_gola_large_universe.py  (single entrypoint)
  patches/            # patched_02/04 (import repointed; reference only)
  configs/            # config_local.json
  smoke_test/         # make_synthetic_parquets.py
  requirements_local.txt
```

Outputs are written under `--output-root` as
`run_YYYYMMDD_HHMMSS_<label>/` with subfolders `manifests/ schema_audit/
daily_events/ ml/ weekly_core/ combined_trades/ metrics/ logs/ audit/` plus a
stable `_ticker_cache/` (enables resume).

## Install

```bat
pip install -r requirements_local.txt
```

## Commands (Windows cmd)

Set once for convenience:

```bat
set PQ=E:\US Data Parquet\stock\full\1min\adj_splitdiv
set OUT=C:\Users\ravin\OneDrive\Desktop\00_Best_Ever_QullaBEE\QullaBEE Revisited\Claude KAND OUTPUT
set RUN=python "C:\Users\ravin\OneDrive\Desktop\00_Best_Ever_QullaBEE\QullaBEE Revisited\Claude KAND\runners\run_gola_large_universe.py"
```

**A. Schema audit only — first 100**
```bat
%RUN% --parquet-dir "%PQ%" --output-root "%OUT%" --start-index 0 --end-index 100 --mode schema_audit_only
```

**B. Full primary candidate — first 100**
```bat
%RUN% --parquet-dir "%PQ%" --output-root "%OUT%" --start-index 0 --end-index 100 --mode full --candidate primary --workers 4
```

**C. Full all candidates — first 100**
```bat
%RUN% --parquet-dir "%PQ%" --output-root "%OUT%" --start-index 0 --end-index 100 --mode full --candidate all --workers 4
```

**D. Resume a failed/interrupted run** (reuses `_ticker_cache`; add `--force` to recompute)
```bat
%RUN% --parquet-dir "%PQ%" --output-root "%OUT%" --start-index 0 --end-index 100 --mode full --candidate all --resume
```

**E. Expand to first 500**
```bat
%RUN% --parquet-dir "%PQ%" --output-root "%OUT%" --start-index 0 --end-index 500 --mode full --candidate all --workers 4
```

**F. Full universe (~7,500)**
```bat
%RUN% --parquet-dir "%PQ%" --output-root "%OUT%" --start-index 0 --end-index 7500 --mode full --candidate all --workers 6
```

Size-ranked universe instead of alphabetical: add `--sort size_desc`.
Include premarket+RTH: add `--session all` (default `rth` = 09:30–16:00 NY).

## Smoke test (no real data needed)

```bat
python smoke_test\make_synthetic_parquets.py C:\tmp\synthetic_parquet
%RUN% --parquet-dir C:\tmp\synthetic_parquet --output-root C:\tmp\gola_out --start-index 0 --end-index 3 --mode full --candidate all
```

## Flags

`--mode {schema_audit_only|daily_booster_only|ml_train_only|weekly_core_only|combine_only|full}`
`--candidate {primary|weekly_improvement|safer_daily|all}`
`--sort {name|size_desc}` `--session {rth|all}`
`--start-index N --end-index M --max-files K`
`--force` (ignore cache) `--resume` `--workers N`
