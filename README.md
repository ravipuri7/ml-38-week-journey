# ml-38-week-journey — GOLA / QullaBEE Revisited

This repo holds the **GOLA Recursive ML Rel/Off** large-universe validation
toolkit (scale-up / audit / reproducibility of the frozen engine on a wide US
1-minute parquet universe).

> ## Environment note (important)
> The original brief targets local Windows paths (`E:\US Data Parquet\...`,
> `C:\Users\ravin\...\Claude KAND[ OUTPUT]`). This work was produced in a remote
> **Linux** container that has **no access to those drives**, so the engine
> could not be run against the real first-100 parquets here. Instead the full
> runnable toolkit was built and **smoke-tested end-to-end on synthetic
> parquets**, then committed for you to run locally pointed at your `E:\` drive.
>
> Also: the uploaded packet shipped **without its core engine module**, so it
> was **reconstructed verbatim** from the two self-contained packet files. See
> `Claude KAND/UNDERSTANDING_OF_PACKAGE.md`.

## Where things are

- **`Claude KAND/`** — code root (engine, tools, runner, patches, configs, docs).
  - Start here: `Claude KAND/README_LOCAL_RUN.md` (install + exact Windows
    commands A–F), `Claude KAND/UNDERSTANDING_OF_PACKAGE.md`,
    `Claude KAND/NO_LOOKAHEAD_AUDIT_LOCAL_RUN.md`.
- **`Claude KAND OUTPUT/`** — run outputs. Contains
  `smoke_run_3files_synthetic/` as proof-of-life (synthetic, plumbing-only
  metrics; the full artifact set is present).

## Quickstart (local)

```bat
pip install -r "Claude KAND\requirements_local.txt"
python "Claude KAND\runners\run_gola_large_universe.py" ^
  --parquet-dir "E:\US Data Parquet\stock\full\1min\adj_splitdiv" ^
  --output-root "...\Claude KAND OUTPUT" ^
  --start-index 0 --end-index 100 --mode full --candidate primary --workers 4
```
