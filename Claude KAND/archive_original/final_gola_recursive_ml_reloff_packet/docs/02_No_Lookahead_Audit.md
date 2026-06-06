# No-Lookahead Audit Notes

## Confirmed clean components

- Daily booster enters using developing daily HA shadow-blue, sampled intraday.
- Entry uses next real 1-minute open after the detection timestamp.
- FE-quality features are detection-time features only.
- Weekly detour core uses developing weekly shadow evidence sampled intraday.
- Rejected hindsight diagnostic is excluded from counted results.

## Explicitly rejected as lookahead-risky

- Selecting the first daily-blue lead after knowing the completed weekly phase.
- Using completed weekly phase membership to decide the entry date.
- Training ML inside the same deployment runner.
- Same-day orange-open exits that assume completed daily orange before the open.

## Remaining research caution

The final numbers are sandbox research results. They need larger local OOS validation with the same no-lookahead contract.
