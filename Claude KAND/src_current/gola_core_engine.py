#!/usr/bin/env python3
# =============================================================================
# GOLA CORE ENGINE  (reconstructed shared module)
# =============================================================================
# WHY THIS FILE EXISTS
# --------------------
# Every orchestration script in the uploaded packet (02/04/05 and the two
# reference runners) imports a core module via:
#
#     importlib.util.spec_from_file_location(
#         'runner', '/mnt/data/prefork_shadow_orange_no_lookahead_one_stop_ALL_VARIANTS.py')
#
# That core module was NOT shipped inside the packet, so nothing in the packet
# can run as-is.  Fortunately the *exact* primitive definitions it must have
# contained are present, inline and identical, in two packet files that ARE
# self-contained:
#
#     code/01_large_universe_entry_ml_trainer.py
#     code/reference_selected_universe_runner_frozen_ml.py
#
# This module lifts those authoritative definitions verbatim (standardize_raw,
# resample, daily, heikin, rma, dmi, gate, wt/rsi/cci/enrich_tf, shadow_day,
# process_file, perf, summarize) and adds the weekly-detour core helpers ported
# verbatim from code/04_weekly_detour_intraday_shadow_core.py.  It therefore
# reproduces the frozen engine's behaviour rather than guessing at it.
#
# NO-LOOKAHEAD CONTRACT (unchanged from the audited packet):
#   * Daily entry  : developing daily HA shadow-blue, sampled intraday; enter on
#                    the next real 1-minute open AFTER the detection timestamp.
#   * Daily exit   : developing daily NORMAL shadow-orange (+ confirmed-orange
#                    next-open fallback). Shadow uses only day-so-far OHLC and
#                    prior completed daily state.
#   * Weekly core  : developing weekly HA shadow evidence (week-to-date OHLC +
#                    prior completed weekly state), enter next 1-min open.
#   * ML features  : detection-time only.
#
# CONFIGURABLE CONSTANTS are module globals; call configure(...) before use.
# =============================================================================
import warnings
from pathlib import Path
warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd

# ----------------------------- CONFIG ---------------------------------------
DMI_LEN = 14
ADX_LEN = 5
DI_THRESH = 20.0
SAMPLE_MIN = 5
MAX_SCAN_DAYS = 180
START = pd.Timestamp('2020-01-01')
WARM = pd.Timestamp('2018-01-01')
SESSION = 'rth'            # 'rth' = 09:30-16:00 NY only; 'all' = keep every bar
SESSION_START = '09:30'
SESSION_END = '16:00'


def configure(**kw):
    """Override engine constants from the runner/config before processing."""
    g = globals()
    for k, v in kw.items():
        K = k.upper()
        if K in g and v is not None:
            if K in ('START', 'WARM'):
                g[K] = pd.Timestamp(v)
            elif K in ('DMI_LEN', 'ADX_LEN', 'SAMPLE_MIN', 'MAX_SCAN_DAYS'):
                g[K] = int(v)
            elif K == 'DI_THRESH':
                g[K] = float(v)
            else:
                g[K] = v
    return snapshot()


def snapshot():
    return {
        'DMI_LEN': DMI_LEN, 'ADX_LEN': ADX_LEN, 'DI_THRESH': DI_THRESH,
        'SAMPLE_MIN': SAMPLE_MIN, 'MAX_SCAN_DAYS': MAX_SCAN_DAYS,
        'START': str(START), 'WARM': str(WARM), 'SESSION': SESSION,
        'SESSION_START': SESSION_START, 'SESSION_END': SESSION_END,
    }


# =============================================================================
# PRIMITIVES  (verbatim from 01_large_universe_entry_ml_trainer.py)
# =============================================================================
def standardize_raw(raw):
    """Robust schema standardiser. Returns a datetime-indexed frame with
    lowercase open/high/low/close/volume + a normalized 'date' column,
    warmup-filtered and (optionally) restricted to the regular US session."""
    cols = {str(c).lower(): c for c in raw.columns}
    dt = None
    for cand in ['datetime', 'date', 'timestamp', 'time', 'dt']:
        if cand in cols:
            dt = cols[cand]; break
    if dt is None:
        raw = raw.reset_index()
        cols = {str(c).lower(): c for c in raw.columns}
        for cand in ['datetime', 'date', 'timestamp', 'time', 'dt', 'index']:
            if cand in cols:
                dt = cols[cand]; break
    ren = {}
    # PATCH (local): also accept short OHLCV names (o/h/l/c/v, vol) so the engine
    # matches the robust audit reader. Canonical packet only handled open/Open.
    short = {'open': ['o'], 'high': ['h'], 'low': ['l'], 'close': ['c'], 'volume': ['v', 'vol']}
    for s in ['open', 'high', 'low', 'close', 'volume']:
        if s in cols:
            ren[cols[s]] = s
        elif s.capitalize() in raw.columns:
            ren[s.capitalize()] = s
        else:
            for alt in short[s]:
                if alt in cols:
                    ren[cols[alt]] = s
                    break
    if dt:
        ren[dt] = 'datetime'
    df = raw.rename(columns=ren).copy()
    if 'volume' not in df:
        df['volume'] = 0.0
    need = ['datetime', 'open', 'high', 'low', 'close', 'volume']
    miss = [c for c in need if c not in df]
    if miss:
        raise ValueError(f'missing {miss} columns={list(raw.columns[:10])}')
    df = df[need].copy()
    df['datetime'] = pd.to_datetime(df.datetime, errors='coerce')
    for c in ['open', 'high', 'low', 'close', 'volume']:
        df[c] = pd.to_numeric(df[c], errors='coerce')
    df = df.dropna(subset=['datetime', 'open', 'high', 'low', 'close']).drop_duplicates('datetime').sort_values('datetime')
    df = df[df.datetime >= WARM]
    if str(SESSION).lower() == 'rth':
        t = df.datetime.dt.time
        df = df[(t >= pd.Timestamp(SESSION_START).time()) & (t < pd.Timestamp(SESSION_END).time())]
    df['date'] = df.datetime.dt.normalize()
    return df.set_index('datetime')[['open', 'high', 'low', 'close', 'volume', 'date']].astype(
        {'open': 'float64', 'high': 'float64', 'low': 'float64', 'close': 'float64', 'volume': 'float64'})


def resample(df, rule):
    return df.resample(rule, label='right', closed='right').agg(
        {'open': 'first', 'high': 'max', 'low': 'min', 'close': 'last', 'volume': 'sum'}).dropna()


def daily(df):
    g = df.groupby('date', sort=True)
    out = pd.DataFrame({'open': g.open.first(), 'high': g.high.max(), 'low': g.low.min(),
                        'close': g.close.last(), 'volume': g.volume.sum()})
    out.index = pd.to_datetime(out.index)
    return out


def heikin(df):
    o, h, l, c = [df[x].to_numpy(float) for x in ['open', 'high', 'low', 'close']]
    hc = (o + h + l + c) / 4
    ho = np.full(len(hc), np.nan)
    if len(hc):
        ho[0] = (o[0] + c[0]) / 2
        for i in range(1, len(hc)):
            ho[i] = (ho[i - 1] + hc[i - 1]) / 2
    return pd.DataFrame({'open': ho, 'high': np.maximum.reduce([h, ho, hc]),
                         'low': np.minimum.reduce([l, ho, hc]), 'close': hc,
                         'volume': df.volume.to_numpy(float)}, index=df.index)


def rma(s, n):
    vals = pd.Series(s, dtype=float).to_numpy(float)
    out = np.full(len(vals), np.nan)
    st = None
    for i in range(n - 1, len(vals)):
        w = vals[i - n + 1:i + 1]
        if np.isfinite(w).all():
            out[i] = w.mean(); st = i + 1; break
    if st is None:
        return pd.Series(out, index=s.index)
    for j in range(st, len(vals)):
        out[j] = out[j - 1] if not np.isfinite(vals[j]) else (out[j - 1] * (n - 1) + vals[j]) / n
    return pd.Series(out, index=s.index)


def dmi(df):
    h, l, c = df.high, df.low, df.close
    up = h.diff(); dn = -l.diff()
    pdm = ((up > dn) & (up > 0)) * up
    mdm = ((dn > up) & (dn > 0)) * dn
    pc = c.shift(1)
    tr = pd.concat([(h - l).abs(), (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)
    trur = rma(tr, DMI_LEN); pr = rma(pdm.fillna(0), DMI_LEN); mr = rma(mdm.fillna(0), DMI_LEN)
    pdi = 100 * pr / trur; mdi = 100 * mr / trur
    dx = 100 * (pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan)
    adx = rma(dx.fillna(0), ADX_LEN)
    out = df.copy()
    out['pDI'] = pdi; out['mDI'] = mdi; out['adx'] = adx
    out['plusDM_rma'] = pr; out['minusDM_rma'] = mr; out['trur_rma'] = trur
    out['blue'] = adx > adx.shift(1)
    out['blue_ignition'] = (adx > adx.shift(1)) & (adx.shift(1) <= adx.shift(2))
    out['orange_ignition'] = (adx <= adx.shift(1)) & (adx.shift(1) > adx.shift(2))
    out['bull_blue'] = out.blue & (pdi > mdi)
    out['bull_blue_ignition'] = out.blue_ignition & (pdi > mdi)
    out['bull_orange_ignition'] = out.orange_ignition & (pdi > mdi)
    return out


def gate(st):
    out = []; go = ff = sb = had = False; pp = pm = pa = pa2 = np.nan
    for r in st.itertuples():
        p, m, a = r.pDI, r.mDI, r.adx
        if not all(np.isfinite(x) for x in [p, m, a, pp, pm, pa, pa2]):
            out.append(False); pa2 = pa; pa = a; pp = p; pm = m; continue
        if not p > m:
            go = ff = sb = had = False
        else:
            t1 = (p > m and pp <= pm and p > DI_THRESH and pp <= DI_THRESH and not ff)
            blue = (a > pa and pa <= pa2); orange = (a <= pa and pa > pa2)
            if go:
                if a > pa: had = True
                if orange and had: go = ff = had = False
            if t1:
                go = True; ff = True; sb = True; had = False
            elif blue and p > m:
                if sb: sb = False
                elif not ff: go = True; ff = True; had = True
        out.append(go); pa2 = pa; pa = a; pp = p; pm = m
    ret = st.copy(); ret['tbc_gate'] = out
    return ret


def wt(df, n1=10, n2=21):
    ap = (df.high + df.low + df.close) / 3
    esa = ap.ewm(span=n1, adjust=False, min_periods=n1).mean()
    d = (ap - esa).abs().ewm(span=n1, adjust=False, min_periods=n1).mean()
    ci = (ap - esa) / (0.015 * d.replace(0, np.nan))
    wt1 = ci.ewm(span=n2, adjust=False, min_periods=n2).mean()
    wt2 = wt1.rolling(4, min_periods=1).mean()
    return wt1, wt2


def rsi(s, n=14):
    d = s.diff(); up = d.clip(lower=0); dn = (-d).clip(lower=0)
    rs = up.ewm(alpha=1 / n, adjust=False, min_periods=n).mean() / dn.ewm(alpha=1 / n, adjust=False, min_periods=n).mean().replace(0, np.nan)
    return 100 - 100 / (1 + rs)


def cci(df, n=20):
    tp = (df.high + df.low + df.close) / 3
    ma = tp.rolling(n, min_periods=n).mean()
    md = (tp - ma).abs().rolling(n, min_periods=n).mean()
    return (tp - ma) / (0.015 * md.replace(0, np.nan))


def enrich_tf(df):
    out = dmi(df)
    out['wt1'], out['wt2'] = wt(df)
    out['wt_diff'] = out.wt1 - out.wt2
    out['rsi14'] = rsi(df.close)
    out['cci20'] = cci(df)
    out['occ'] = df.close.ewm(span=8, adjust=False, min_periods=8).mean() - df.open.ewm(span=8, adjust=False, min_periods=8).mean()
    return out


def shadow_day(day, st, date, use_ha=True):
    if day is None or date not in st.index:
        return pd.DataFrame()
    i = st.index.get_loc(date)
    if i < 2:
        return pd.DataFrame()
    prev = st.iloc[i - 1]; prev2 = st.iloc[i - 2]
    if not (np.isfinite(prev.adx) and np.isfinite(prev2.adx) and np.isfinite(prev.trur_rma)):
        return pd.DataFrame()
    n = len(day)
    if n < SAMPLE_MIN:
        return pd.DataFrame()
    idx = np.arange(SAMPLE_MIN - 1, n, SAMPLE_MIN); sub = day.iloc[idx]
    rh = day.high.cummax().iloc[idx].to_numpy(float)
    rl = day.low.cummin().iloc[idx].to_numpy(float)
    rc = sub.close.to_numpy(float)
    cv = day.volume.cumsum().iloc[idx].to_numpy(float)
    ro = float(day.open.iloc[0])
    if use_ha:
        ho = (float(prev.open) + float(prev.close)) / 2
        cc = (ro + rh + rl + rc) / 4
        h = np.maximum.reduce([rh, np.full_like(rh, ho), cc])
        l = np.minimum.reduce([rl, np.full_like(rl, ho), cc])
    else:
        h, l = rh, rl
    up = h - float(prev.high); dn = float(prev.low) - l
    pdm = np.where((up > dn) & (up > 0), up, 0)
    mdm = np.where((dn > up) & (dn > 0), dn, 0)
    tr = np.maximum.reduce([h - l, np.abs(h - float(prev.close)), np.abs(l - float(prev.close))])
    trur = (float(prev.trur_rma) * (DMI_LEN - 1) + tr) / DMI_LEN
    pr = (float(prev.plusDM_rma) * (DMI_LEN - 1) + pdm) / DMI_LEN
    mr = (float(prev.minusDM_rma) * (DMI_LEN - 1) + mdm) / DMI_LEN
    pdi = 100 * pr / np.where(trur == 0, np.nan, trur)
    mdi = 100 * mr / np.where(trur == 0, np.nan, trur)
    dx = 100 * np.abs(pdi - mdi) / np.where(pdi + mdi == 0, np.nan, pdi + mdi)
    adx = (float(prev.adx) * (ADX_LEN - 1) + dx) / ADX_LEN
    res = pd.DataFrame({'datetime': sub.index, 'pDI_shadow': pdi, 'mDI_shadow': mdi, 'adx_shadow': adx,
                        'real_close': rc, 'real_high_sofar': rh, 'real_low_sofar': rl, 'cum_volume': cv})
    res['blue_ign'] = (res.adx_shadow > float(prev.adx)) & (float(prev.adx) <= float(prev2.adx)) & (res.pDI_shadow > res.mDI_shadow)
    res['bull_blue'] = (res.adx_shadow > float(prev.adx)) & (res.pDI_shadow > res.mDI_shadow)
    res['orange_any'] = (res.adx_shadow <= float(prev.adx)) & (float(prev.adx) > float(prev2.adx))
    res['orange_bull'] = res.orange_any & (res.pDI_shadow > res.mDI_shadow)
    res['orange_after_prev_bull'] = res.orange_any & bool(prev.pDI > prev.mDI and prev.adx > prev2.adx)
    res['shadow_adx_slope'] = res.adx_shadow - float(prev.adx)
    res['shadow_di_spread'] = res.pDI_shadow - res.mDI_shadow
    return res


def next_open_idx(index, ts):
    i = index.searchsorted(pd.Timestamp(ts), side='right')
    return None if i >= len(index) else int(i)


def max_high_between(df, start_ts, end_ts):
    lo = df.index.searchsorted(pd.Timestamp(start_ts), side='left')
    hi = df.index.searchsorted(pd.Timestamp(end_ts), side='right')
    if hi <= lo:
        return np.nan, pd.NaT
    s = df.high.iloc[lo:hi]
    if s.empty:
        return np.nan, pd.NaT
    j = s.idxmax()
    return float(s.loc[j]), pd.Timestamp(j)


# Feature list used by the entry-quality ML (verbatim).
FEATURES = ['risk_lsf1', 'range_ratio_sofar', 'close_loc', 'vol_pace_ratio', 'shadow_adx_slope',
            'shadow_di_spread', 'shadow_adx', 'shadow_pdi', 'shadow_mdi', 'fuel_count', 'core_fuel_count',
            'structure_count', 'close_loc_x_range', 'close_loc_x_fuel', 'range_exp_1p2', 'range_exp_1p5',
            'range_exp_2p0', 'close_top30', 'close_top20', 'align2h_ha_norm', 'align2h_ha', 'break10',
            'break20', 'normal_align', 'vol_pace_1p2', 'vol_pace_1p5', 'gap_pct', 'time_frac',
            'prior_atr_pct', 'prior_range_pct', 'h2_di_spread', 'h2_adx_slope', 'h2_adx', 'h2_wt_diff',
            'h2_rsi14', 'h2_occ', 'h2_cci20']


def process_file(path):
    """Daily-booster event/trade extraction for one parquet (verbatim from the
    canonical packet runner). Emits one row per (entry, exit_rule, strategy,
    risk_model). Includes all four exit rules incl. shadow_bull_orange_5m."""
    sym = Path(path).stem.upper()
    raw = pd.read_parquet(path); df = standardize_raw(raw)
    if len(df) < 1000:
        return pd.DataFrame()
    idx = df.index; d = daily(df)
    if len(d) < 80:
        return pd.DataFrame()
    pc = d.close.shift(1)
    tr = pd.concat([(d.high - d.low).abs(), (d.high - pc).abs(), (d.low - pc).abs()], axis=1).max(axis=1)
    d['ATR14_prev'] = tr.rolling(14, min_periods=5).mean().shift(1)
    d['avg_range20_prev'] = (d.high - d.low).rolling(20, min_periods=5).mean().shift(1)
    d['prev_high10'] = d.high.rolling(10, min_periods=2).max().shift(1)
    d['prev_high20'] = d.high.rolling(20, min_periods=5).max().shift(1)
    d['avg_vol20_prev'] = d.volume.rolling(20, min_periods=5).mean().shift(1)
    d['prior_range_pct'] = ((d.high - d.low) / d.close).shift(1)
    d['gap_pct'] = d.open / d.close.shift(1)
    ha = dmi(heikin(d)); norm = dmi(d)
    weekly = gate(dmi(heikin(resample(d, 'W-FRI')))); monthly = gate(dmi(heikin(resample(d, 'ME'))))
    h2 = enrich_tf(resample(df, '2h')); h2ha = enrich_tf(heikin(resample(df, '2h')))
    groups = {pd.Timestamp(k): v for k, v in df.groupby('date', sort=True)}
    date_list = list(d.index); date_arr = np.array(date_list, dtype='datetime64[ns]')
    opens = {pd.Timestamp(k): (v.index[0], float(v.open.iloc[0])) for k, v in groups.items() if len(v)}
    sha_cache = {}; sn_cache = {}
    for date in date_list:
        if date in groups:
            sha_cache[date] = shadow_day(groups[date], ha, date, True)
            sn_cache[date] = shadow_day(groups[date], norm, date, False)
    rows = []
    for date in [x for x in date_list if x >= START]:
        pw = weekly.index.searchsorted(date, side='left') - 1
        pm = monthly.index.searchsorted(date, side='left') - 1
        if not ((pw >= 0 and bool(weekly.tbc_gate.iloc[pw])) or (pm >= 0 and bool(monthly.tbc_gate.iloc[pm]))):
            continue
        sha = sha_cache.get(date, pd.DataFrame())
        if sha.empty:
            continue
        cc = sha[sha.blue_ign]
        if cc.empty:
            continue
        er = cc.iloc[0]; det = pd.Timestamp(er.datetime); ei = next_open_idx(idx, det)
        if ei is None:
            continue
        entry_ts = idx[ei]; entry = float(df.open.iloc[ei])
        pos = norm.index.searchsorted(date, side='right'); win = norm.iloc[pos:pos + MAX_SCAN_DAYS]
        oo = win[win.orange_ignition.fillna(False)]
        if oo.empty:
            continue
        orange_date = pd.Timestamp(oo.index[0])
        nd_pos = np.searchsorted(date_arr, np.datetime64(orange_date), side='right')
        if nd_pos >= len(date_list):
            continue
        fallback_day = pd.Timestamp(date_list[nd_pos]); fallback_ts, fallback_px = opens.get(fallback_day, (None, np.nan))
        if fallback_ts is None or fallback_ts <= entry_ts:
            continue

        def scan(col):
            sp = np.searchsorted(date_arr, np.datetime64(date), side='left')
            ep = min(len(date_list), sp + MAX_SCAN_DAYS)
            for dd in date_list[sp:ep]:
                sn = sn_cache.get(pd.Timestamp(dd), pd.DataFrame())
                if sn.empty:
                    continue
                if pd.Timestamp(dd) == pd.Timestamp(date):
                    sn = sn[sn.datetime >= entry_ts]
                if sn.empty:
                    continue
                c = sn[sn[col]]
                if len(c):
                    return pd.Timestamp(c.iloc[0].datetime)
            return pd.NaT

        exit_detect = {
            'shadow_orange_any_5m': scan('orange_any'),
            'shadow_bull_orange_5m': scan('orange_bull'),
            'shadow_orange_after_prev_bull_5m': scan('orange_after_prev_bull'),
            'confirmed_orange_next_open': fallback_ts,
        }
        low_sf = float(er.real_low_sofar); high_sf = float(er.real_high_sofar); close_sf = float(er.real_close)
        rng = max(high_sf - low_sf, 1e-12)
        avg = d.loc[date, 'avg_range20_prev']; rr = rng / avg if np.isfinite(avg) and avg > 0 else 0
        cl = (close_sf - low_sf) / rng
        prevh10 = d.loc[date, 'prev_high10']; prevh20 = d.loc[date, 'prev_high20']; avgvol = d.loc[date, 'avg_vol20_prev']
        mins = (det.hour * 60 + det.minute) - (9 * 60 + 30); tf = max(1, mins + 1) / 390
        volratio = (float(er.cum_volume) / avgvol / tf) if np.isfinite(avgvol) and avgvol > 0 else 0
        risk_lsf1 = max((entry - low_sf) / entry, .01); risk_lsf2 = max((entry - low_sf) / entry, .02)
        atr = d.loc[date, 'ATR14_prev']; atrpct = atr / entry if np.isfinite(atr) and atr > 0 else 0
        risks = {'ATR0.3': 0.3 * atrpct if atrpct > 0 else risk_lsf1, 'ATR0.5': 0.5 * atrpct if atrpct > 0 else risk_lsf1,
                 'ATR0.6': 0.6 * atrpct if atrpct > 0 else risk_lsf1, 'ATR0.9': 0.9 * atrpct if atrpct > 0 else risk_lsf1,
                 'LSF1': risk_lsf1, 'LSF2': risk_lsf2}
        sn = sn_cache.get(date, pd.DataFrame()); normal_align = False
        if not sn.empty:
            tmp = sn[sn.datetime <= det]; normal_align = bool(len(tmp) and tmp.iloc[-1].bull_blue)
        p2 = h2.index.searchsorted(entry_ts, side='left') - 1
        align2h_ha_norm = align2h_ha = False
        h2f = {'h2_di_spread': 0, 'h2_adx_slope': 0, 'h2_adx': 0, 'h2_wt_diff': 0, 'h2_rsi14': 50, 'h2_occ': 0, 'h2_cci20': 0}
        if p2 >= 1:
            a, ap = h2.iloc[p2], h2.iloc[p2 - 1]; ah, ahp = h2ha.iloc[p2], h2ha.iloc[p2 - 1]
            align2h_ha = bool(ah.pDI > ah.mDI and ah.adx > ahp.adx)
            align2h_ha_norm = bool(align2h_ha and a.pDI > a.mDI and a.adx > ap.adx)
            h2f = {'h2_di_spread': float(a.pDI - a.mDI) if np.isfinite(a.pDI) else 0,
                   'h2_adx_slope': float(a.adx - ap.adx) if np.isfinite(a.adx) and np.isfinite(ap.adx) else 0,
                   'h2_adx': float(a.adx) if np.isfinite(a.adx) else 0,
                   'h2_wt_diff': float(a.wt_diff) if np.isfinite(a.wt_diff) else 0,
                   'h2_rsi14': float(a.rsi14) if np.isfinite(a.rsi14) else 50,
                   'h2_occ': float(a.occ) if np.isfinite(a.occ) else 0,
                   'h2_cci20': float(a.cci20) if np.isfinite(a.cci20) else 0}
        feats = {'range_exp_1p2': int(rr >= 1.2), 'range_exp_1p5': int(rr >= 1.5), 'range_exp_2p0': int(rr >= 2),
                 'close_top30': int(cl >= .7), 'close_top20': int(cl >= .8), 'align2h_ha_norm': int(align2h_ha_norm),
                 'align2h_ha': int(align2h_ha), 'break10': int(np.isfinite(prevh10) and high_sf > prevh10),
                 'break20': int(np.isfinite(prevh20) and high_sf > prevh20), 'normal_align': int(normal_align),
                 'vol_pace_1p2': int(volratio >= 1.2), 'vol_pace_1p5': int(volratio >= 1.5)}
        fuel = sum(feats.values())
        core = feats['range_exp_1p2'] + feats['close_top30'] + feats['normal_align'] + feats['vol_pace_1p2']
        struct = feats['align2h_ha_norm'] + feats['break10'] + feats['break20'] + feats['normal_align']
        offered_high, offered_ts = max_high_between(df, entry_ts, fallback_ts)
        offered = offered_high / entry - 1 if np.isfinite(offered_high) and entry > 0 else np.nan
        if not np.isfinite(offered):
            continue
        common = {'symbol': sym, 'entry_day': date, 'det_ts': det, 'entry_ts': entry_ts, 'entry_price': entry,
                  'orange_date': orange_date, 'fallback_exit_ts': fallback_ts, 'fallback_exit_price': fallback_px,
                  'offered_mfe_pct': offered, 'offered_peak_ts': offered_ts, 'risk_lsf1': risk_lsf1,
                  'risk_lsf2': risk_lsf2, 'range_ratio_sofar': rr, 'close_loc': cl, 'vol_pace_ratio': volratio,
                  'shadow_adx_slope': float(er.shadow_adx_slope), 'shadow_di_spread': float(er.shadow_di_spread),
                  'shadow_adx': float(er.adx_shadow), 'shadow_pdi': float(er.pDI_shadow), 'shadow_mdi': float(er.mDI_shadow),
                  'fuel_count': fuel, 'core_fuel_count': core, 'structure_count': struct,
                  'close_loc_x_range': cl * feats['range_exp_1p2'], 'close_loc_x_fuel': cl * fuel,
                  'gap_pct': float(d.loc[date, 'gap_pct']) if np.isfinite(d.loc[date, 'gap_pct']) else 0,
                  'time_frac': tf, 'prior_atr_pct': atrpct,
                  'prior_range_pct': float(d.loc[date, 'prior_range_pct']) if np.isfinite(d.loc[date, 'prior_range_pct']) else 0,
                  **feats, **h2f}
        variant_map = {
            'Base aggressive ATR0.3': ('Base', 'ATR0.3', True),
            'Base aggressive ATR0.5': ('Base', 'ATR0.5', True),
            'Base practical low-so-far 1%': ('Base', 'LSF1', True),
            'Base conservative ATR0.9': ('Base', 'ATR0.9', True),
            'Base smoother low-so-far 2%': ('Base', 'LSF2', True),
            'Balanced FE ATR0.5': ('Balanced FE', 'ATR0.5', bool(align2h_ha_norm and (feats['range_exp_1p2'] or feats['break10'] or feats['normal_align']))),
            'Balanced FE low-so-far 1%': ('Balanced FE', 'LSF1', bool(align2h_ha_norm and (feats['range_exp_1p2'] or feats['break10'] or feats['normal_align']))),
            'Press aggressive ATR0.3': ('Press', 'ATR0.3', bool(feats['range_exp_1p2'] and feats['close_top30'] and align2h_ha_norm)),
            'Press ATR0.5': ('Press', 'ATR0.5', bool(feats['range_exp_1p2'] and feats['close_top30'] and align2h_ha_norm)),
            'Press smoother ATR0.6': ('Press', 'ATR0.6', bool(feats['range_exp_1p2'] and feats['close_top30'] and align2h_ha_norm)),
            'Press clean low-so-far 1%': ('Press', 'LSF1', bool(feats['range_exp_1p2'] and feats['close_top30'] and align2h_ha_norm)),
            'Press smoother low-so-far 2%': ('Press', 'LSF2', bool(feats['range_exp_1p2'] and feats['close_top30'] and align2h_ha_norm)),
        }
        for rule, ts in exit_detect.items():
            if pd.isna(ts) or ts <= entry_ts or ts > fallback_ts:
                ts = fallback_ts; px = fallback_px; actual_ts = fallback_ts
            elif rule.startswith('shadow'):
                xi = next_open_idx(idx, ts)
                if xi is None:
                    continue
                actual_ts = idx[xi]; px = float(df.open.iloc[xi])
            else:
                actual_ts = fallback_ts; px = fallback_px
            ret = px / entry - 1
            for strat, (sleeve, rn, ok) in variant_map.items():
                if not ok:
                    continue
                risk = risks.get(rn, np.nan)
                if not (np.isfinite(risk) and risk > 0):
                    continue
                rows.append({**common, 'strategy': strat, 'sleeve': sleeve, 'exit_rule': rule, 'risk_model': rn,
                             'risk_pct': risk, 'exit_ts': actual_ts, 'exit_price': px, 'ret_pct': ret, 'R': ret / risk,
                             'capture_ratio': ret / offered if offered > 0 else np.nan,
                             'giveback_pct': offered - ret if offered > 0 else np.nan,
                             'used_fallback_for_shadow': bool(actual_ts == fallback_ts and rule.startswith('shadow'))})
    return pd.DataFrame(rows)


# =============================================================================
# PERFORMANCE HELPERS
# =============================================================================
def perf_rets(r):
    """Full metric bundle from an R-stream (verbatim from 04)."""
    r = np.asarray(pd.Series(r).replace([np.inf, -np.inf], np.nan).dropna().values, float)
    if len(r) == 0:
        return dict(N=0, SumR=0, AvgR=np.nan, MedianR=np.nan, WR=np.nan, PF=np.nan, MaxDD_R=np.nan,
                    SQN_down=np.nan, Sharpe=np.nan, Sortino=np.nan, Calmar_R=np.nan, BestR=np.nan, WorstR=np.nan)
    w = r[r > 0]; l = r[r < 0]; cum = np.cumsum(r)
    peak = np.maximum.accumulate(np.r_[0, cum])[:-1]; dd = float(np.max(peak - cum)) if len(cum) else 0.0
    mean = float(np.mean(r)); std = float(np.std(r, ddof=1)) if len(r) > 1 else np.nan
    down = np.minimum(r, 0); ddv = np.sqrt(np.mean(down * down))
    return dict(N=len(r), SumR=float(np.sum(r)), AvgR=mean, MedianR=float(np.median(r)), WR=float((r > 0).mean()),
                PF=float(w.sum() / abs(l.sum())) if len(l) and abs(l.sum()) > 1e-12 else np.inf, MaxDD_R=dd,
                SQN_down=float(mean / ddv * np.sqrt(len(r))) if ddv > 1e-12 else np.inf,
                Sharpe=float(mean / std * np.sqrt(len(r))) if std and std > 1e-12 else np.nan,
                Sortino=float(mean / ddv * np.sqrt(len(r))) if ddv > 1e-12 else np.inf,
                Calmar_R=float(np.sum(r) / dd) if dd > 1e-12 else np.inf, BestR=float(np.max(r)), WorstR=float(np.min(r)))


def perf(df, rcol='R'):
    r = pd.to_numeric(df[rcol], errors='coerce').replace([np.inf, -np.inf], np.nan).dropna().values
    if len(r) == 0:
        return {'N': 0}
    w = r[r > 0]; l = r[r < 0]; cum = np.cumsum(r)
    peak = np.maximum.accumulate(np.r_[0, cum])[:-1]; dd = float(np.max(peak - cum)) if len(cum) else 0.0
    down = np.minimum(r, 0); ddv = np.sqrt(np.mean(down * down))
    out = {'N': len(r), 'SumR': float(r.sum()), 'AvgR': float(r.mean()), 'MedianR': float(np.median(r)),
           'WR': float((r > 0).mean()), 'PF': float(w.sum() / abs(l.sum())) if len(l) and abs(l.sum()) > 1e-12 else np.inf,
           'MaxDD_R': dd, 'SQN_down': float(r.mean() / ddv * np.sqrt(len(r))) if ddv > 1e-12 else np.inf,
           'BestR': float(r.max()), 'WorstR': float(r.min()),
           'MedianRetPct': float(df.ret_pct.median()) if 'ret_pct' in df else np.nan,
           'MedianOfferedMFE': float(df.offered_mfe_pct.median()) if 'offered_mfe_pct' in df else np.nan,
           'MedianCapture': float(df.capture_ratio.median()) if 'capture_ratio' in df else np.nan,
           'MeanCapture': float(df.capture_ratio.mean()) if 'capture_ratio' in df else np.nan,
           'MedianGiveback': float(df.giveback_pct.median()) if 'giveback_pct' in df else np.nan}
    for th in [.05, .10, .20]:
        if 'offered_mfe_pct' in df:
            g = df[df.offered_mfe_pct >= th]
            if len(g):
                out[f'N_FE{int(th * 100)}'] = len(g)
                out[f'MedianCapture_FE{int(th * 100)}'] = float(g.capture_ratio.median())
                out[f'WeightedCapture_FE{int(th * 100)}'] = float(g.ret_pct.sum() / g.offered_mfe_pct.sum()) if abs(g.offered_mfe_pct.sum()) > 1e-12 else np.nan
    return out


def summarize(df, cols, rcol='R'):
    rows = []
    for keys, g in df.groupby(cols, dropna=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        rows.append({**dict(zip(cols, keys)), **perf(g, rcol)})
    return pd.DataFrame(rows)


# =============================================================================
# WEEKLY DETOUR CORE  (ported verbatim from 04_weekly_detour_intraday_shadow_core.py)
# =============================================================================
def week_start_from_end(wend):
    return (pd.Timestamp(wend) - pd.Timedelta(days=4)).normalize()


def next_bar_open_after(df, ts):
    i = df.index.searchsorted(pd.Timestamp(ts), side='right')
    if i >= len(df):
        return pd.NaT, np.nan
    return pd.Timestamp(df.index[i]), float(df.open.iloc[i])


def max_daily_high_between(d, st_day, en_day):
    sub = d[(d.index >= pd.Timestamp(st_day).normalize()) & (d.index <= pd.Timestamp(en_day).normalize())]
    if sub.empty:
        return np.nan, pd.NaT
    j = sub.high.idxmax()
    return float(sub.high.loc[j]), pd.Timestamp(j)


def max_minute_high_between(df, st, en):
    lo = df.index.searchsorted(pd.Timestamp(st), side='left'); hi = df.index.searchsorted(pd.Timestamp(en), side='right')
    if hi <= lo:
        return np.nan, pd.NaT
    s = df.high.iloc[lo:hi]
    if s.empty:
        return np.nan, pd.NaT
    j = s.idxmax()
    return float(s.loc[j]), pd.Timestamp(j)


def build_phase_defs(df, d, weekly_ha, monthly_ha, sym):
    wrows = []; gates = weekly_ha.tbc_gate.fillna(False).astype(bool).values; idx = list(weekly_ha.index); i = 0
    while i < len(idx):
        if not gates[i]:
            i += 1; continue
        st = week_start_from_end(idx[i]); j = i
        while j + 1 < len(idx) and gates[j + 1]:
            j += 1
        en = pd.Timestamp(idx[j]).normalize()
        if en >= START:
            ds = d[(d.index >= st) & (d.index <= en)]
            if len(ds):
                entry = float(ds.open.iloc[0]); h, ht = max_daily_high_between(d, st, en)
                off = h / entry - 1 if entry > 0 and np.isfinite(h) else np.nan
                if np.isfinite(off) and off > 0:
                    wrows.append({'symbol': sym, 'phase_start': st, 'phase_end': en, 'phase_offered_mfe_pct': off, 'phase_peak_day': ht})
        i = j + 1
    mrows = []; gates = monthly_ha.tbc_gate.fillna(False).astype(bool).values; idx = list(monthly_ha.index); i = 0
    while i < len(idx):
        if not gates[i]:
            i += 1; continue
        st = pd.Timestamp(idx[i]).normalize(); j = i
        while j + 1 < len(idx) and gates[j + 1]:
            j += 1
        en = pd.Timestamp(idx[j]).normalize()
        if en >= START:
            ds = d[(d.index >= st) & (d.index <= en)]
            if len(ds):
                entry = float(ds.open.iloc[0]); h, ht = max_daily_high_between(d, st, en)
                off = h / entry - 1 if entry > 0 and np.isfinite(h) else np.nan
                if np.isfinite(off) and off > 0:
                    mrows.append({'symbol': sym, 'phase_start': st, 'phase_end': en, 'phase_offered_mfe_pct': off, 'phase_peak_day': ht})
        i = j + 1
    return pd.DataFrame(wrows), pd.DataFrame(mrows)


def sample_week_rows(wk, minutes):
    if minutes <= 5:
        return wk.iloc[np.arange(4, len(wk), 5)]
    sampled = resample(wk[['open', 'high', 'low', 'close', 'volume']], f'{minutes}min')
    sampled = sampled[(sampled.index >= wk.index[0]) & (sampled.index <= wk.index[-1])]
    return sampled


def weekly_shadow_values(wk, sample, prev, prev2):
    if sample.empty:
        return pd.DataFrame()
    pos = wk.index.searchsorted(sample.index, side='right') - 1
    valid = pos >= 0
    if not np.any(valid):
        return pd.DataFrame()
    sample = sample.iloc[np.where(valid)[0]].copy(); pos = pos[valid]
    cum_high = wk.high.cummax().to_numpy(float); cum_low = wk.low.cummin().to_numpy(float)
    rh = cum_high[pos]; rl = cum_low[pos]; rc = sample.close.to_numpy(float); ro = float(wk.open.iloc[0])
    ho = (float(prev.open) + float(prev.close)) / 2
    hc = (ro + rh + rl + rc) / 4
    h = np.maximum.reduce([rh, np.full_like(rh, ho), hc]); l = np.minimum.reduce([rl, np.full_like(rl, ho), hc])
    up = h - float(prev.high); dn = float(prev.low) - l
    pdm = np.where((up > dn) & (up > 0), up, 0.0); mdm = np.where((dn > up) & (dn > 0), dn, 0.0)
    tr = np.maximum.reduce([h - l, np.abs(h - float(prev.close)), np.abs(l - float(prev.close))])
    trur = (float(prev.trur_rma) * (DMI_LEN - 1) + tr) / DMI_LEN
    pr = (float(prev.plusDM_rma) * (DMI_LEN - 1) + pdm) / DMI_LEN
    mr = (float(prev.minusDM_rma) * (DMI_LEN - 1) + mdm) / DMI_LEN
    pdi = 100 * pr / np.where(trur == 0, np.nan, trur); mdi = 100 * mr / np.where(trur == 0, np.nan, trur)
    dx = 100 * np.abs(pdi - mdi) / np.where(pdi + mdi == 0, np.nan, pdi + mdi)
    adx = (float(prev.adx) * (ADX_LEN - 1) + dx) / ADX_LEN
    out = pd.DataFrame({'datetime': list(sample.index), 'pDI_shadow': pdi, 'mDI_shadow': mdi, 'adx_shadow': adx})
    out['B'] = (out.pDI_shadow > out.mDI_shadow) & (float(prev.pDI) <= float(prev.mDI))
    out['B1'] = (out.pDI_shadow > 20) & (float(prev.pDI) <= 20) & (out.pDI_shadow > out.mDI_shadow)
    out['pdi_above20'] = (out.pDI_shadow > 20) & (out.pDI_shadow > out.mDI_shadow)
    out['slope'] = (out.adx_shadow > float(prev.adx)) & (out.pDI_shadow > out.mDI_shadow)
    out['blueign'] = (out.adx_shadow > float(prev.adx)) & (float(prev.adx) <= float(prev2.adx)) & (out.pDI_shadow > out.mDI_shadow)
    out['di_spread'] = out.pDI_shadow - out.mDI_shadow
    out['adx_slope'] = out.adx_shadow - float(prev.adx)
    return out


def choose_trigger(sh, grade):
    if sh.empty:
        return None
    if grade == 'B1':
        mask = sh['B1']
    elif grade == 'PDI20':
        mask = sh['pdi_above20']
    elif grade == 'SLOPE':
        mask = sh['slope']
    elif grade == 'B1_OR_SLOPE':
        mask = sh['B1'] | sh['slope']
    elif grade == 'BLUEIGN':
        mask = sh['blueign']
    else:
        mask = sh['blueign']
    c = sh[mask.fillna(False)]
    if len(c):
        return c.iloc[0]
    return None


def weekly_core_for_symbol(path, daily_entry_ts):
    """Run the weekly-detour campaign-core engine for one parquet.

    daily_entry_ts: iterable of daily-booster entry timestamps for this symbol
    (the daily blue 'lead' the weekly detour requires). Returns
    (core_trades_df, weekly_phase_defs_df, monthly_phase_defs_df).

    Verbatim port of process_symbol() from 04, with the daily lead supplied by
    the caller instead of read from a hardcoded /mnt/data CSV."""
    path = Path(path)
    sym = path.stem.upper()
    raw = pd.read_parquet(path); df = standardize_raw(raw); df = df[df.index >= WARM]
    if len(df) < 1000:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
    d = daily(df)
    if len(d) < 80:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
    weekly_ohlc = resample(d, 'W-FRI')
    weekly_ha = gate(dmi(heikin(weekly_ohlc)))
    weekly_norm = dmi(weekly_ohlc)
    monthly_ha = gate(dmi(heikin(resample(d, 'ME'))))
    weekly_ph, monthly_ph = build_phase_defs(df, d, weekly_ha, monthly_ha, sym)
    ev_times = [pd.Timestamp(x) for x in daily_entry_ts if pd.notna(x) and pd.Timestamp(x) >= START]
    ev_times = sorted(ev_times)
    ev_by_week = {}
    for ts in ev_times:
        w = ts.to_period('W-FRI').end_time.normalize(); ev_by_week.setdefault(w, []).append(ts)
    date_list = list(d.index)
    opens = {pd.Timestamp(k): (v.index[0], float(v.open.iloc[0])) for k, v in df.groupby('date', sort=True) if len(v)}
    core = []
    active_until = {}
    grades = ['PDI20', 'SLOPE', 'B1_OR_SLOPE', 'BLUEIGN']
    sample_mins = [5, 15, 30, 60]
    for wi, wl0 in enumerate(weekly_ha.index):
        wl = pd.Timestamp(wl0).normalize()
        if wl < START or wi < 2:
            continue
        prev = weekly_ha.iloc[wi - 1]; prev2 = weekly_ha.iloc[wi - 2]
        if not (np.isfinite(prev.adx) and np.isfinite(prev2.adx) and np.isfinite(prev.trur_rma) and np.isfinite(prev.pDI) and np.isfinite(prev.mDI)):
            continue
        ws = week_start_from_end(wl)
        pm = monthly_ha.index.searchsorted(ws, side='left') - 1
        if not (pm >= 0 and bool(monthly_ha.tbc_gate.iloc[pm])):
            continue
        if bool(weekly_ha.tbc_gate.iloc[wi - 1]):
            continue
        if wl not in ev_by_week:
            continue
        first_lead = min(ev_by_week[wl])
        wk = df[(df.index.normalize() >= ws) & (df.index.normalize() <= wl)]
        if len(wk) < 10:
            continue
        pos = weekly_norm.index.searchsorted(wl, side='right'); oo = weekly_norm.iloc[pos:pos + 80]
        oo = oo[oo.orange_ignition.fillna(False)]
        if oo.empty:
            continue
        orange_w = pd.Timestamp(oo.index[0]).normalize()
        nd = [x for x in date_list if x.normalize() > orange_w]
        if not nd:
            continue
        fallback_day = pd.Timestamp(nd[0]); fallback_ts, fallback_px = opens.get(fallback_day, (pd.NaT, np.nan))
        if pd.isna(fallback_ts):
            continue
        for mins in sample_mins:
            sample = sample_week_rows(wk, mins)
            sample = sample[sample.index >= first_lead]
            if sample.empty:
                continue
            sh = weekly_shadow_values(wk, sample, prev, prev2)
            if sh.empty:
                continue
            for grade in grades:
                family = f'weekly_detour_{mins}m_{grade}'
                if ws <= active_until.get(family, pd.Timestamp.min):
                    continue
                trig = choose_trigger(sh, grade)
                if trig is None:
                    continue
                det_ts = pd.Timestamp(trig.datetime)
                entry_ts, entry = next_bar_open_after(df, det_ts)
                if pd.isna(entry_ts) or entry_ts >= fallback_ts:
                    continue
                offh, offts = max_minute_high_between(df, entry_ts, fallback_ts)
                offered = offh / entry - 1 if entry > 0 and np.isfinite(offh) else np.nan
                if not (np.isfinite(offered) and offered > 0):
                    continue
                low_sofar = float(wk.loc[:det_ts].low.min()) if len(wk.loc[:det_ts]) else float(wk.low.min())
                risk = max((entry - low_sofar) / entry, 0.02)
                policies = {f'{family}__normal_orange': (fallback_ts, fallback_px)}
                for pol, (exts, expx) in policies.items():
                    real = expx / entry - 1
                    core.append({'symbol': sym, 'core_policy': pol, 'core_family': family, 'sample_min': mins,
                                 'grade': grade, 'core_entry_ts': entry_ts, 'core_entry_day': entry_ts.normalize(),
                                 'core_exit_ts': exts, 'core_exit_day': pd.Timestamp(exts).normalize(),
                                 'core_ret_pct': real, 'core_risk_pct': risk, 'core_R': real / risk if risk > 0 else np.nan,
                                 'core_offered_mfe_pct': offered, 'core_reloff': real / offered if offered else np.nan,
                                 'core_peak_ts': offts, 'week_label': wl, 'first_daily_lead_ts': first_lead, 'det_ts': det_ts,
                                 'shadow_pDI': float(trig.pDI_shadow), 'shadow_mDI': float(trig.mDI_shadow),
                                 'shadow_adx': float(trig.adx_shadow), 'shadow_adx_slope': float(trig.adx_slope),
                                 'shadow_di_spread': float(trig.di_spread)})
                active_until[family] = fallback_ts
    return pd.DataFrame(core), weekly_ph, monthly_ph
