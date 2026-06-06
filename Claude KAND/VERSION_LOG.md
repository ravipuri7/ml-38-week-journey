# VERSION_LOG

| Version | Timestamp | Summary | Files changed | Outputs changed | Known issues |
|---|---|---|---|---|---|
| iter_001 | 2026-06-06 | Reconstruct missing core engine; build single large-universe runner (discovery/audit/daily-booster/OOF+frozen ML/weekly-core/combine/metrics/reports), resumable cache, full logging. Smoke-tested on 3 synthetic parquets. | `src_current/gola_core_engine.py`, `tools/{parquet_reader,ml_runner,metrics}.py`, `runners/run_gola_large_universe.py`, `patches/patched_0{2,4}_*.py`, `configs/config_local.json`, `requirements_local.txt`, docs | none (first local build) | reconstruction (not bit-exact); `--workers` sequential for now |

## Detail — iter_001

- **What changed / reason:** packet shipped without its core engine module, so
  every script failed to import. Reconstructed it verbatim from the two
  self-contained packet files and wrapped a robust large-universe runner around
  it. See `CHANGELOG_LOCAL.md`.
- **Before:** unrunnable (missing module + missing sandbox CSV).
- **After:** end-to-end run on synthetic data produced the full artifact set;
  resume confirmed.
- **No-lookahead:** preserved (see `NO_LOOKAHEAD_AUDIT_LOCAL_RUN.md`).

## Conventions

- Each new code iteration: copy working tree into `iter_NNN_YYYYMMDD_HHMMSS_*`
  (locally on the user's machine — this repo keeps `Claude KAND/` as the live
  src). Originals never overwritten (`archive_original/`).
- Each output run is timestamped: `OUTPUT_ROOT/run_YYYYMMDD_HHMMSS_<label>/`,
  and embeds `manifests/REPRO_MANIFEST.json` (command, args, versions, code
  hashes, engine config).
