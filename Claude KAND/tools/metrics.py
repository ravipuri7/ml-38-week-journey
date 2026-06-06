#!/usr/bin/env python3
# =============================================================================
# GOLA METRICS  -- combined-book metrics + all required breakdowns/exports.
# Phase-based Daily/Weekly/Monthly Rel/Off follow the packet combiner (05) so
# the headline numbers are comparable to the frozen reference metrics.
# =============================================================================
import numpy as np
import pandas as pd
from pathlib import Path


def _rstream_perf(r, engine):
    return engine.perf_rets(r)


def phase_sums(phases, trades, datecol, retcol):
    """Sum realized return that falls inside each phase window, per symbol.
    Verbatim logic from packet combiner 05."""
    if phases is None or len(phases) == 0:
        return pd.Series(dtype=float)
    ph = phases.reset_index(drop=True).copy(); ph['phase_id'] = np.arange(len(ph))
    ph['phase_start'] = pd.to_datetime(ph.phase_start).dt.normalize()
    ph['phase_end'] = pd.to_datetime(ph.phase_end).dt.normalize()
    out = np.zeros(len(ph))
    if trades is None or len(trades) == 0:
        return pd.Series(out, index=ph.phase_id)
    tr = trades.copy(); tr[datecol] = pd.to_datetime(tr[datecol]).dt.normalize()
    tr[retcol] = pd.to_numeric(tr[retcol], errors='coerce').fillna(0.0)
    for sym, pidx in ph.groupby('symbol').groups.items():
        pgrp = ph.loc[pidx]; tg = tr[tr.symbol == sym]
        if tg.empty:
            continue
        dates = tg[datecol].values.astype('datetime64[D]'); rets = tg[retcol].values.astype(float)
        for _, row in pgrp.iterrows():
            st = np.datetime64(row.phase_start.date()); en = np.datetime64(row.phase_end.date())
            out[int(row.phase_id)] = np.nansum(rets[(dates >= st) & (dates <= en)])
    return pd.Series(out, index=ph.phase_id)


def phase_reloff(phases, realized_series):
    if phases is None or len(phases) == 0:
        return dict(RelOff=np.nan, Median=np.nan, PctGE08=np.nan, PctGE10=np.nan, N=0)
    x = phases.reset_index(drop=True).copy(); x['phase_id'] = np.arange(len(x))
    x['realized'] = realized_series.reindex(x.phase_id).fillna(0).values
    x['phase_reloff'] = x.realized / x.phase_offered_mfe_pct
    return dict(RelOff=float(x.realized.sum() / x.phase_offered_mfe_pct.sum()) if abs(x.phase_offered_mfe_pct.sum()) > 1e-12 else np.nan,
                Median=float(x.phase_reloff.median()), PctGE08=float((x.phase_reloff >= 0.8).mean()),
                PctGE10=float((x.phase_reloff >= 1.0).mean()), N=len(x))


def build_position_log(daily_df, core_df, core_mult):
    """Unify daily booster (sized) + weekly core (sized by core_mult) into one
    position log with book/entry_type tags."""
    parts = []
    if daily_df is not None and len(daily_df):
        d = daily_df.copy()
        parts.append(pd.DataFrame({
            'symbol': d.symbol, 'ts': pd.to_datetime(d.entry_ts), 'entry_day': pd.to_datetime(d.entry_day),
            'exit_ts': pd.to_datetime(d.get('exit_ts')), 'R': pd.to_numeric(d.sized_R, errors='coerce'),
            'ret_pct': pd.to_numeric(d.sized_ret_pct, errors='coerce'), 'offered_mfe_pct': pd.to_numeric(d.offered_mfe_pct, errors='coerce'),
            'ml_bucket': d.get('ml_bucket', 'Normal/base'), 'book': 'daily_booster', 'entry_type': 'daily_shadow'}))
    if core_df is not None and len(core_df):
        c = core_df.copy()
        parts.append(pd.DataFrame({
            'symbol': c.symbol, 'ts': pd.to_datetime(c.core_entry_ts), 'entry_day': pd.to_datetime(c.core_entry_day),
            'exit_ts': pd.to_datetime(c.core_exit_ts), 'R': pd.to_numeric(c.core_R, errors='coerce') * core_mult,
            'ret_pct': pd.to_numeric(c.core_ret_pct, errors='coerce') * core_mult, 'offered_mfe_pct': pd.to_numeric(c.core_offered_mfe_pct, errors='coerce'),
            'ml_bucket': 'core', 'book': 'weekly_core', 'entry_type': 'weekly_detour'}))
    if not parts:
        return pd.DataFrame(columns=['symbol', 'ts', 'entry_day', 'exit_ts', 'R', 'ret_pct', 'offered_mfe_pct', 'ml_bucket', 'book', 'entry_type'])
    pos = pd.concat(parts, ignore_index=True).sort_values('ts').reset_index(drop=True)
    return pos


def _hold_hours(pos):
    h = (pd.to_datetime(pos.exit_ts) - pd.to_datetime(pos.ts)).dt.total_seconds() / 3600.0
    return h


def _group_metrics(pos, by, engine):
    rows = []
    for key, g in pos.groupby(by):
        m = engine.perf_rets(g.R)
        m[by] = key
        m['N_trades'] = len(g)
        m['SumRet'] = float(pd.to_numeric(g.ret_pct, errors='coerce').sum())
        m['SumOffered'] = float(pd.to_numeric(g.offered_mfe_pct, errors='coerce').sum())
        m['RealizedOverOffered'] = m['SumRet'] / m['SumOffered'] if abs(m['SumOffered']) > 1e-12 else np.nan
        rows.append(m)
    df = pd.DataFrame(rows)
    if len(df):
        cols = [by] + [c for c in df.columns if c != by]
        df = df[cols]
    return df


def compute_candidate(outdir, candidate_name, daily_df, core_df, core_mult, weekly_ph, monthly_ph, engine, write=True):
    """Compute the full metric bundle for one candidate. Writes per-candidate
    CSVs when write=True. Returns a headline dict for comparison/summary."""
    outdir = Path(outdir)
    pos = build_position_log(daily_df, core_df, core_mult)

    # ---- phase-based Daily/Weekly/Monthly Rel/Off (packet definition) ------
    daily_reloff = np.nan
    if daily_df is not None and len(daily_df):
        so = pd.to_numeric(daily_df.offered_mfe_pct, errors='coerce').sum()
        sr = pd.to_numeric(daily_df.sized_ret_pct, errors='coerce').sum()
        daily_reloff = float(sr / so) if abs(so) > 1e-12 else np.nan

    wb = phase_sums(weekly_ph, daily_df, 'entry_day', 'sized_ret_pct') if (daily_df is not None and len(daily_df)) else pd.Series(dtype=float)
    mb = phase_sums(monthly_ph, daily_df, 'entry_day', 'sized_ret_pct') if (daily_df is not None and len(daily_df)) else pd.Series(dtype=float)
    if core_df is not None and len(core_df):
        cc = core_df.copy(); cc['core_sized_ret_pct'] = pd.to_numeric(cc.core_ret_pct, errors='coerce') * core_mult
        wc = phase_sums(weekly_ph, cc, 'core_entry_day', 'core_sized_ret_pct')
        mc = phase_sums(monthly_ph, cc, 'core_entry_day', 'core_sized_ret_pct')
    else:
        wc = pd.Series(dtype=float); mc = pd.Series(dtype=float)
    w_real = wb.add(wc, fill_value=0) if len(wb) or len(wc) else pd.Series(dtype=float)
    m_real = mb.add(mc, fill_value=0) if len(mb) or len(mc) else pd.Series(dtype=float)
    wk = phase_reloff(weekly_ph, w_real); mo = phase_reloff(monthly_ph, m_real)

    overall = engine.perf_rets(pos.R)
    overall.update({
        'candidate': candidate_name, 'core_mult': core_mult,
        'N_trades': len(pos), 'N_symbols': int(pos.symbol.nunique()) if len(pos) else 0,
        'Daily_RelOff': daily_reloff, 'Weekly_RelOff': wk['RelOff'], 'Monthly_RelOff': mo['RelOff'],
        'Weekly_MedianPhaseRelOff': wk['Median'], 'Monthly_MedianPhaseRelOff': mo['Median'],
        'Weekly_PctPhase_GE_0p8': wk['PctGE08'], 'Monthly_PctPhase_GE_0p8': mo['PctGE08'],
        'SumRet': float(pd.to_numeric(pos.ret_pct, errors='coerce').sum()) if len(pos) else np.nan,
        'SumOffered': float(pd.to_numeric(pos.offered_mfe_pct, errors='coerce').sum()) if len(pos) else np.nan,
        'RealizedOverOffered': (float(pd.to_numeric(pos.ret_pct, errors='coerce').sum() / pd.to_numeric(pos.offered_mfe_pct, errors='coerce').sum())
                                if len(pos) and abs(pd.to_numeric(pos.offered_mfe_pct, errors='coerce').sum()) > 1e-12 else np.nan),
        'MedianOfferedMFE': float(pd.to_numeric(pos.offered_mfe_pct, errors='coerce').median()) if len(pos) else np.nan,
        'AvgHoldHours': float(_hold_hours(pos).mean()) if len(pos) else np.nan,
        'Weekly_PhaseN': wk['N'], 'Monthly_PhaseN': mo['N'],
    })

    if not write:
        return overall, pos

    cdir = outdir / 'metrics' / candidate_name
    cdir.mkdir(parents=True, exist_ok=True)

    pd.DataFrame([overall]).to_csv(cdir / 'OVERALL_METRICS.csv', index=False)

    # by book
    book_rows = []
    for book in ['daily_booster', 'weekly_core']:
        g = pos[pos.book == book]
        if len(g):
            m = engine.perf_rets(g.R); m['book'] = book; m['N_trades'] = len(g); book_rows.append(m)
    cm = engine.perf_rets(pos.R); cm['book'] = 'combined'; cm['N_trades'] = len(pos); book_rows.append(cm)
    pd.DataFrame(book_rows).to_csv(cdir / 'METRICS_BY_BOOK.csv', index=False)

    # by ticker
    if len(pos):
        tk = _group_metrics(pos, 'symbol', engine)
        first_last = pos.groupby('symbol').agg(first_date=('entry_day', 'min'), last_date=('entry_day', 'max'))
        tk = tk.merge(first_last, left_on='symbol', right_index=True, how='left')
        total_R = pos.R.sum()
        tk['contrib_to_total_R'] = tk['SumR'] / total_R if abs(total_R) > 1e-12 else np.nan
        tk = tk.sort_values('SumR', ascending=False)
        tk.to_csv(cdir / 'METRICS_BY_TICKER.csv', index=False)

        # by year
        py = pos.copy(); py['year'] = pd.to_datetime(py.entry_day).dt.year
        yr = _group_metrics(py, 'year', engine)
        nsym = py.groupby('year').symbol.nunique().rename('N_symbols')
        yr = yr.merge(nsym, left_on='year', right_index=True, how='left').sort_values('year')
        yr.to_csv(cdir / 'METRICS_BY_YEAR.csv', index=False)

        # by month
        pm = pos.copy(); pm['month'] = pd.to_datetime(pm.entry_day).dt.to_period('M').astype(str)
        mo_df = _group_metrics(pm, 'month', engine).sort_values('month')
        mo_df.to_csv(cdir / 'METRICS_BY_MONTH.csv', index=False)

        # by ml bucket (daily book)
        db = pos[pos.book == 'daily_booster']
        if len(db):
            _group_metrics(db, 'ml_bucket', engine).to_csv(cdir / 'METRICS_BY_ML_BUCKET.csv', index=False)

        # by entry type
        _group_metrics(pos, 'entry_type', engine).to_csv(cdir / 'METRICS_BY_ENTRY_TYPE.csv', index=False)

        # equity + drawdown curves
        eq = pos[['ts', 'symbol', 'book', 'R']].copy()
        eq['cum_R'] = eq.R.cumsum()
        peak = eq.cum_R.cummax(); eq['drawdown_R'] = eq.cum_R - peak
        eq.to_csv(cdir / 'EQUITY_CURVE.csv', index=False)
        eq[['ts', 'cum_R', 'drawdown_R']].to_csv(cdir / 'DRAWDOWN_CURVE.csv', index=False)

        # trade logs
        pos.to_csv(cdir / 'COMBINED_POSITION_LOG.csv', index=False)
        pos[pos.book == 'daily_booster'].to_csv(cdir / 'TRADE_LOG_DAILY_BOOSTER.csv', index=False)
        pos[pos.book == 'weekly_core'].to_csv(cdir / 'TRADE_LOG_WEEKLY_CORE.csv', index=False)
        pos.to_csv(cdir / 'TRADE_LOG_FULL.csv', index=False)

    return overall, pos
