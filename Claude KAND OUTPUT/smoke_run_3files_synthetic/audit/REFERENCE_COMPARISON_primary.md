# Reference Comparison — primary (primary_Watch_60mPDI20)

- Daily booster: size_mode=REL_MAX exit_rule=shadow_bull_orange_5m
- Weekly core: weekly_detour_60m_PDI20__normal_orange core_mult=15

| Metric | Reference | First-run | Abs diff | % diff |
|---|---:|---:|---:|---:|
| Daily_RelOff | 0.896 | 2.5831 | 1.6871 | 188.3% |
| Weekly_RelOff | 0.565 | 3.2000 | 2.6350 | 466.4% |
| Monthly_RelOff | 2.328 | 6.3890 | 4.0610 | 174.4% |
| AvgR | 10.01 | 14.8221 | 4.8121 | 48.1% |
| PF | 3.78 | 36.9966 | 33.2166 | 878.7% |
| SQN_down | 18.97 | 55.3943 | 36.4243 | 192.0% |
| MaxDD_R | 291.59 | 35.9722 | -255.6178 | -87.7% |
| Calmar_R | 20.26 | 62.6308 | 42.3708 | 209.1% |
| Sharpe | 2.71 | 3.0173 | 0.3073 | 11.3% |
| Sortino | 18.97 | 55.3943 | 36.4243 | 192.0% |

## Interpretation

These first-run numbers come from the RECONSTRUCTED engine (the packet shipped without its core module) and a different/wider universe + a fresh ML brain trained on this slice. They are NOT expected to reproduce the original sandbox values exactly. Read direction and structure, not equality. See RUN_SUMMARY.md for the PASS / WATCH / FAIL / NEEDS FULLER RUN verdict.