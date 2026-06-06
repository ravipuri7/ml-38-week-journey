#!/usr/bin/env python3
# =============================================================================
# GOLA PARQUET READER + SCHEMA AUDIT
# Deterministic discovery, schema-tolerant reading, OHLC validation, skip
# reasons. Memory-safe: one file at a time.
# =============================================================================
import numpy as np
import pandas as pd
from pathlib import Path

OHLC_VARIANTS = {
    'datetime': ['datetime', 'date', 'timestamp', 'time', 'dt', 'Datetime', 'DateTime', 'Date', 'Timestamp'],
    'open': ['open', 'Open', 'o', 'O'],
    'high': ['high', 'High', 'h', 'H'],
    'low': ['low', 'Low', 'l', 'L'],
    'close': ['close', 'Close', 'c', 'C'],
    'volume': ['volume', 'Volume', 'v', 'V', 'vol'],
}


def discover_parquets(parquet_dir, sort='name', recursive=False):
    """Return a deterministically sorted list of parquet Paths.
    sort: 'name' (alphabetical by stem) or 'size_desc' (largest file first)."""
    base = Path(parquet_dir)
    if not base.exists():
        raise FileNotFoundError(f'PARQUET_DIR does not exist: {base}')
    files = sorted(base.rglob('*.parquet') if recursive else base.glob('*.parquet'))
    if sort == 'size_desc':
        files = sorted(files, key=lambda p: (-p.stat().st_size, p.stem.upper()))
    else:  # 'name' -> deterministic alphabetical by uppercased stem
        files = sorted(files, key=lambda p: p.stem.upper())
    return files


def infer_ticker(path):
    return Path(path).stem.upper()


def audit_file(path, session='rth'):
    """Read + validate one parquet. Returns a meta dict; never raises."""
    path = Path(path)
    meta = {'ticker': infer_ticker(path), 'file_path': str(path), 'file_size_bytes': path.stat().st_size if path.exists() else 0,
            'status': 'ok', 'skip_reason': '', 'rows_raw': 0, 'rows_session': 0, 'bad_ohlc_rows': 0,
            'dup_ts_rows': 0, 'neg_vol_rows': 0, 'date_start': '', 'date_end': '', 'n_days': 0,
            'has_symbol_col': False, 'tz_aware': False, 'columns_raw': ''}
    try:
        raw = pd.read_parquet(path)
    except Exception as e:
        meta['status'] = 'skipped'; meta['skip_reason'] = f'read_error: {e!r}'; return meta
    meta['columns_raw'] = ','.join(map(str, raw.columns[:12]))
    meta['has_symbol_col'] = any(str(c).lower() in ('symbol', 'ticker') for c in raw.columns)
    cols = {str(c).lower(): c for c in raw.columns}

    dtc = next((cols[c] for v in [OHLC_VARIANTS['datetime']] for c in [x.lower() for x in v] if c in cols), None)
    work = raw
    if dtc is None:
        work = raw.reset_index(); cols = {str(c).lower(): c for c in work.columns}
        dtc = next((cols[c] for c in ['datetime', 'date', 'timestamp', 'time', 'dt', 'index'] if c in cols), None)
    if dtc is None:
        meta['status'] = 'skipped'; meta['skip_reason'] = 'no_datetime_column'; return meta

    def find(group):
        for cand in OHLC_VARIANTS[group]:
            if cand.lower() in cols:
                return cols[cand.lower()]
        return None
    o, h, l, c = find('open'), find('high'), find('low'), find('close')
    if None in (o, h, l, c):
        meta['status'] = 'skipped'; meta['skip_reason'] = f'missing_ohlc(o={o},h={h},l={l},c={c})'; return meta
    v = find('volume')

    df = pd.DataFrame({'datetime': pd.to_datetime(work[dtc], errors='coerce'),
                       'open': pd.to_numeric(work[o], errors='coerce'), 'high': pd.to_numeric(work[h], errors='coerce'),
                       'low': pd.to_numeric(work[l], errors='coerce'), 'close': pd.to_numeric(work[c], errors='coerce'),
                       'volume': pd.to_numeric(work[v], errors='coerce') if v else 0.0})
    meta['rows_raw'] = int(len(df))
    meta['tz_aware'] = bool(getattr(df.datetime.dt, 'tz', None) is not None)
    df = df.dropna(subset=['datetime', 'open', 'high', 'low', 'close'])
    meta['dup_ts_rows'] = int(df.datetime.duplicated().sum())
    df = df.drop_duplicates('datetime').sort_values('datetime')
    if df.datetime.dt.tz is not None:
        df['datetime'] = df.datetime.dt.tz_convert('America/New_York').dt.tz_localize(None)

    pos = (df[['open', 'high', 'low', 'close']] > 0).all(axis=1)
    hi_ok = df.high >= df[['open', 'close', 'low']].max(axis=1)
    lo_ok = df.low <= df[['open', 'close', 'high']].min(axis=1)
    bad = ~(pos & hi_ok & lo_ok)
    meta['bad_ohlc_rows'] = int(bad.sum())
    if v:
        meta['neg_vol_rows'] = int((df.volume < 0).sum())

    if str(session).lower() == 'rth':
        t = df.datetime.dt.time
        df = df[(t >= pd.Timestamp('09:30').time()) & (t < pd.Timestamp('16:00').time())]
    meta['rows_session'] = int(len(df))
    if len(df):
        meta['date_start'] = str(df.datetime.min()); meta['date_end'] = str(df.datetime.max())
        meta['n_days'] = int(df.datetime.dt.normalize().nunique())
    if meta['rows_session'] < 1000:
        meta['status'] = 'skipped'; meta['skip_reason'] = f'too_few_session_rows({meta["rows_session"]})'
    elif meta['n_days'] < 80:
        meta['status'] = 'skipped'; meta['skip_reason'] = f'too_few_days({meta["n_days"]})'
    elif meta['bad_ohlc_rows'] > 0.05 * max(meta['rows_raw'], 1):
        meta['status'] = 'skipped'; meta['skip_reason'] = f'excess_bad_ohlc({meta["bad_ohlc_rows"]})'
    return meta
