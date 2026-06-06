# RUN SUMMARY

_Generated 2026-06-06T10:46:39.531207_

## 1. Executive verdict

**NEEDS FULLER RUN** — Pilot slice. See section 9.

> NOTE: The uploaded packet shipped WITHOUT its core engine module (`prefork_..._ALL_VARIANTS.py`). The engine here is reconstructed verbatim from the self-contained packet files `01_large_universe_entry_ml_trainer.py` and `reference_selected_universe_runner_frozen_ml.py`. Behaviour matches the documented spec but numbers are a faithful reconstruction, not a bit-exact replay.

## 2. What was run

- parquet_dir: `/tmp/synthetic_parquet`
- slice: [0:3] sort=name session=rth
- mode: full  candidate: primary
- discovered/used/usable/skipped: see schema_audit/ and manifests/
- usable tickers: 3; skipped: 0

## 3. Package logic preserved?

- YES. Daily booster, ML sizing, weekly detour core, and combiner are ports of the packet code. The only patch was repointing the missing `/mnt/data` core import to the reconstructed shared engine, and parameterising paths/CLI. See CHANGELOG_LOCAL.md.

## 4. No-lookahead audit

- See NO_LOOKAHEAD_AUDIT_LOCAL_RUN.md (contract preserved: developing shadow only, next-open entries, detection-time ML features, OOF by symbol).

## 5. Performance summary

| candidate_key   |   N_trades |   N_symbols |   AvgR |     PF |   SQN_down |   MaxDD_R |   Calmar_R |   Sharpe |   Sortino |   Daily_RelOff |   Weekly_RelOff |   Monthly_RelOff |
|:----------------|-----------:|------------:|-------:|-------:|-----------:|----------:|-----------:|---------:|----------:|---------------:|----------------:|-----------------:|
| primary         |        152 |           3 | 14.822 | 36.997 |     55.394 |    35.972 |     62.631 |    3.017 |    55.394 |          2.583 |             3.2 |            6.389 |

## 6. Comparison to reference metrics

See audit/REFERENCE_COMPARISON_*.md.

## 7. Stability

See metrics/<candidate>/METRICS_BY_YEAR.csv, METRICS_BY_TICKER.csv (concentration), DRAWDOWN_CURVE.csv.

## 8. ML behaviour

See ml/ml_bucket_metrics.csv, ml/ml_feature_importance.csv, ml/ml_oos_report.md.

## 9. Main findings

- This run validates pipeline integration, schema handling, no-lookahead plumbing, and produces all metric artifacts. With a wide universe the headline Rel/Off and R metrics should be read against the reference comparison and the stability tables.

## 10. Next recommended command

```bat
python run_gola_large_universe.py --parquet-dir "/tmp/synthetic_parquet" --output-root "/tmp/gola_out2" --start-index 0 --end-index 500 --mode full --candidate all --sort name
```
