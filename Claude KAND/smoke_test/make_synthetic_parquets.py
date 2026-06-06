#!/usr/bin/env python3
# Generate 3 synthetic 1-min RTH parquet files with DELIBERATELY DIFFERENT
# schemas (to exercise the robust reader) and regime-switching trends (to
# produce ADX-blue ignitions / TBC campaigns so the engine yields trades).
import sys
import numpy as np
import pandas as pd
from pathlib import Path

OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path('./synthetic_parquet')
OUT.mkdir(parents=True, exist_ok=True)
START = pd.Timestamp('2018-01-01')
END = pd.Timestamp('2023-12-31')


def trading_minutes():
    days = pd.bdate_range(START, END)
    idx = []
    for d in days:
        idx.append(pd.date_range(d + pd.Timedelta(hours=9, minutes=30), periods=390, freq='1min'))
    return pd.DatetimeIndex(np.concatenate([i.values for i in idx]))


def make_path(seed, base_price):
    rng = np.random.default_rng(seed)
    idx = trading_minutes()
    n = len(idx)
    # regime-switching drift: blocks of ~25 trading days (=9750 min) alternate
    block = 390 * 25
    nblocks = n // block + 1
    regime = rng.choice([1.0, -0.4, 0.05, 1.6], size=nblocks, p=[0.34, 0.18, 0.30, 0.18])
    drift = np.repeat(regime, block)[:n] * 1.2e-5
    vol = 9e-4
    rets = rng.normal(drift, vol)
    price = base_price * np.exp(np.cumsum(rets))
    # build per-minute OHLC around the close path
    close = price
    openp = np.empty(n); openp[0] = base_price; openp[1:] = close[:-1]
    noise = np.abs(rng.normal(0, vol, n)) * close
    high = np.maximum(openp, close) + noise
    low = np.minimum(openp, close) - noise
    vol_series = rng.integers(500, 20000, n).astype(float)
    return idx, openp, high, low, close, vol_series


# File 1: lowercase columns + 'datetime' column
idx, o, h, l, c, v = make_path(1, 50.0)
pd.DataFrame({'datetime': idx, 'open': o, 'high': h, 'low': l, 'close': c, 'volume': v}).to_parquet(OUT / 'SYNTHA.parquet', index=False)

# File 2: Capitalized columns + 'Datetime'
idx, o, h, l, c, v = make_path(2, 120.0)
pd.DataFrame({'Datetime': idx, 'Open': o, 'High': h, 'Low': l, 'Close': c, 'Volume': v}).to_parquet(OUT / 'SYNTHB.parquet', index=False)

# File 3: o/h/l/c/v short names + datetime as INDEX (no volume->test default), symbol col present
idx, o, h, l, c, v = make_path(3, 8.0)
df3 = pd.DataFrame({'o': o, 'h': h, 'l': l, 'c': c, 'v': v, 'symbol': 'SYNTHC'}, index=pd.DatetimeIndex(idx, name='datetime'))
df3.to_parquet(OUT / 'SYNTHC.parquet')

print('wrote 3 synthetic parquets to', OUT)
for p in sorted(OUT.glob('*.parquet')):
    print(' ', p.name, f'{p.stat().st_size/1e6:.1f} MB')
