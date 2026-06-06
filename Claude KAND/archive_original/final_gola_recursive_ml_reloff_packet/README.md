# GOLA Recursive ML Rel/Off Final Packet

This packet freezes the research state reached after the GOLA journey from the NTAP forensic check to the final weekly-detour optimization.

## Final selected research candidate

**Watch + weekly detour 60m PDI20 core**

- Daily booster: `REL_MAX + shadow_bull_orange_5m`
- Weekly campaign core: `weekly_detour_60m_PDI20__normal_orange`
- Core multiplier: `15x`
- Daily Rel/Off: **0.896**
- Weekly Rel/Off: **0.565**
- Monthly Rel/Off: **2.328**
- AvgR: **10.01R**
- PF: **3.78**
- SQN_down / Sortino: **18.97**
- MaxDD_R: **291.59R**
- Calmar_R: **20.26**
- Sharpe: **2.71**

## Important secondary candidate

**Candidate B + weekly detour 15m B1_OR_SLOPE core**

This has lower monthly/portfolio firepower but better weekly Rel/Off.

- Daily booster: `REL_MAX + shadow_orange_after_prev_bull_5m`
- Weekly campaign core: `weekly_detour_15m_B1_OR_SLOPE__normal_orange`
- Core multiplier: `15x`
- Daily Rel/Off: **0.783**
- Weekly Rel/Off: **0.689**
- Monthly Rel/Off: **1.703**
- AvgR: **5.48R**
- PF: **3.05**
- SQN_down / Sortino: **15.30**

## Run order

1. Run daily booster extraction.
2. Train / score FE-quality ML sizing using out-of-fold symbol grouping or frozen local model.
3. Run weekly detour campaign core.
4. Combine daily booster + weekly core and rank by sized Rel/Off + SQN_down.

See `code/RUN_ORDER.md` for details.
