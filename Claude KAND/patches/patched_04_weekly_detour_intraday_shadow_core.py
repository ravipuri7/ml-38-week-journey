# ---------------------------------------------------------------------------
# PATCHED (local): the original imported a core module from
#   /mnt/data/prefork_shadow_orange_no_lookahead_one_stop_ALL_VARIANTS.py
# which was NOT shipped in the packet. This patched copy repoints that import to
# the reconstructed shared engine in ../src_current/gola_core_engine.py.
# NOTE: superseded by runners/run_gola_large_universe.py (which orchestrates the
# same logic with CLI/resume/metrics). Kept for fidelity/traceability only.
# ---------------------------------------------------------------------------
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src_current'))
import gola_core_engine as mod

import importlib.util, pandas as pd, numpy as np, time, zipfile, json, math
from pathlib import Path

# Reuse the audited no-lookahead daily/HA/DMI utilities from the clean runner.
mod.WARM=pd.Timestamp('2018-01-01')
DMI_LEN=mod.DMI_LEN; ADX_LEN=mod.ADX_LEN; START=pd.Timestamp('2020-01-01')
OUT=Path('/mnt/data/weekly_detour_intraday_shadow_v1_outputs'); OUT.mkdir(exist_ok=True)
DAILY_EVENT_PATH=Path('/mnt/data/gola_recursive_ml_core_freeze_combined_outputs/ALL_DAILY_BOOSTER_OOFML_SIZED.csv')
# Use exactly the symbols in the established daily-booster event set, so daily/monthly comparisons are apples-to-apples.


def read_daily_base_events():
    cols=['symbol','entry_ts','entry_day','strategy','exit_rule','size_mode','risk_model']
    ev=pd.read_csv(DAILY_EVENT_PATH,usecols=cols)
    ev=ev[(ev.strategy=='Base practical low-so-far 1%')&(ev.exit_rule=='shadow_orange_any_5m')&(ev.size_mode=='FLAT')&(ev.risk_model=='LSF1')]
    ev['entry_ts']=pd.to_datetime(ev.entry_ts)
    ev['entry_day']=pd.to_datetime(ev.entry_day)
    return ev

DAILY_BASE=read_daily_base_events()
SYMBOLS=sorted([s for s in DAILY_BASE.symbol.unique() if Path(f'/mnt/data/{s}.parquet').exists()])


def week_start_from_end(wend):
    return (pd.Timestamp(wend)-pd.Timedelta(days=4)).normalize()

def next_bar_open_after(df, ts):
    i=df.index.searchsorted(pd.Timestamp(ts), side='right')
    if i>=len(df): return pd.NaT, np.nan
    return pd.Timestamp(df.index[i]), float(df.open.iloc[i])

def max_daily_high_between(d, st_day, en_day):
    sub=d[(d.index>=pd.Timestamp(st_day).normalize())&(d.index<=pd.Timestamp(en_day).normalize())]
    if sub.empty: return np.nan,pd.NaT
    j=sub.high.idxmax(); return float(sub.high.loc[j]), pd.Timestamp(j)

def max_minute_high_between(df, st, en):
    lo=df.index.searchsorted(pd.Timestamp(st),side='left'); hi=df.index.searchsorted(pd.Timestamp(en),side='right')
    if hi<=lo: return np.nan,pd.NaT
    s=df.high.iloc[lo:hi]
    if s.empty: return np.nan,pd.NaT
    j=s.idxmax(); return float(s.loc[j]),pd.Timestamp(j)

def perf_rets(r):
    r=np.asarray(pd.Series(r).replace([np.inf,-np.inf],np.nan).dropna().values,float)
    if len(r)==0:
        return dict(N=0,SumR=0,AvgR=np.nan,MedianR=np.nan,WR=np.nan,PF=np.nan,MaxDD_R=np.nan,SQN_down=np.nan,Sharpe=np.nan,Sortino=np.nan,Calmar_R=np.nan,BestR=np.nan,WorstR=np.nan)
    w=r[r>0]; l=r[r<0]; cum=np.cumsum(r); peak=np.maximum.accumulate(np.r_[0,cum])[:-1]; dd=float(np.max(peak-cum)) if len(cum) else 0.0
    mean=float(np.mean(r)); std=float(np.std(r,ddof=1)) if len(r)>1 else np.nan; down=np.minimum(r,0); ddv=np.sqrt(np.mean(down*down))
    return dict(N=len(r),SumR=float(np.sum(r)),AvgR=mean,MedianR=float(np.median(r)),WR=float((r>0).mean()),PF=float(w.sum()/abs(l.sum())) if len(l) and abs(l.sum())>1e-12 else np.inf,MaxDD_R=dd,SQN_down=float(mean/ddv*np.sqrt(len(r))) if ddv>1e-12 else np.inf,Sharpe=float(mean/std*np.sqrt(len(r))) if std and std>1e-12 else np.nan,Sortino=float(mean/ddv*np.sqrt(len(r))) if ddv>1e-12 else np.inf,Calmar_R=float(np.sum(r)/dd) if dd>1e-12 else np.inf,BestR=float(np.max(r)),WorstR=float(np.min(r)))


def build_phase_defs(df,d,weekly_ha,monthly_ha,sym):
    wrows=[]; gates=weekly_ha.tbc_gate.fillna(False).astype(bool).values; idx=list(weekly_ha.index); i=0
    while i<len(idx):
        if not gates[i]: i+=1; continue
        st=week_start_from_end(idx[i]); j=i
        while j+1<len(idx) and gates[j+1]: j+=1
        en=pd.Timestamp(idx[j]).normalize()
        if en>=START:
            ds=d[(d.index>=st)&(d.index<=en)]
            if len(ds):
                entry=float(ds.open.iloc[0]); h,ht=max_daily_high_between(d,st,en); off=h/entry-1 if entry>0 and np.isfinite(h) else np.nan
                if np.isfinite(off) and off>0: wrows.append({'symbol':sym,'phase_start':st,'phase_end':en,'phase_offered_mfe_pct':off,'phase_peak_day':ht})
        i=j+1
    mrows=[]; gates=monthly_ha.tbc_gate.fillna(False).astype(bool).values; idx=list(monthly_ha.index); i=0
    while i<len(idx):
        if not gates[i]: i+=1; continue
        st=pd.Timestamp(idx[i]).normalize(); j=i
        while j+1<len(idx) and gates[j+1]: j+=1
        en=pd.Timestamp(idx[j]).normalize()
        if en>=START:
            ds=d[(d.index>=st)&(d.index<=en)]
            if len(ds):
                entry=float(ds.open.iloc[0]); h,ht=max_daily_high_between(d,st,en); off=h/entry-1 if entry>0 and np.isfinite(h) else np.nan
                if np.isfinite(off) and off>0: mrows.append({'symbol':sym,'phase_start':st,'phase_end':en,'phase_offered_mfe_pct':off,'phase_peak_day':ht})
        i=j+1
    return pd.DataFrame(wrows),pd.DataFrame(mrows)


def sample_week_rows(wk, minutes):
    # wk is 1-min regular-session rows, indexed by datetime. Sample at N-minute closes.
    if minutes <= 5:
        # previous v5 baseline: every 5th session minute
        return wk.iloc[np.arange(4,len(wk),5)]
    sampled = mod.resample(wk[['open','high','low','close','volume']], f'{minutes}min')
    # Keep only bars that fall inside actual week rows and have a real close. Labels are right-edge times.
    sampled=sampled[(sampled.index>=wk.index[0])&(sampled.index<=wk.index[-1])]
    return sampled


def weekly_shadow_values(wk, sample, prev, prev2):
    # Week-to-date high/low/open/close at each sample time, HA transformed using prior completed weekly HA open/close.
    # Vectorized: map each sampled timestamp to the last 1-min row <= timestamp.
    if sample.empty: return pd.DataFrame()
    pos=wk.index.searchsorted(sample.index, side='right')-1
    valid=pos>=0
    if not np.any(valid): return pd.DataFrame()
    sample=sample.iloc[np.where(valid)[0]].copy(); pos=pos[valid]
    cum_high=wk.high.cummax().to_numpy(float); cum_low=wk.low.cummin().to_numpy(float)
    rh=cum_high[pos]; rl=cum_low[pos]; rc=sample.close.to_numpy(float); ro=float(wk.open.iloc[0])
    ho=(float(prev.open)+float(prev.close))/2
    hc=(ro+rh+rl+rc)/4
    h=np.maximum.reduce([rh,np.full_like(rh,ho),hc]); l=np.minimum.reduce([rl,np.full_like(rl,ho),hc])
    up=h-float(prev.high); dn=float(prev.low)-l
    pdm=np.where((up>dn)&(up>0),up,0.0); mdm=np.where((dn>up)&(dn>0),dn,0.0)
    tr=np.maximum.reduce([h-l,np.abs(h-float(prev.close)),np.abs(l-float(prev.close))])
    trur=(float(prev.trur_rma)*(DMI_LEN-1)+tr)/DMI_LEN
    pr=(float(prev.plusDM_rma)*(DMI_LEN-1)+pdm)/DMI_LEN
    mr=(float(prev.minusDM_rma)*(DMI_LEN-1)+mdm)/DMI_LEN
    pdi=100*pr/np.where(trur==0,np.nan,trur); mdi=100*mr/np.where(trur==0,np.nan,trur)
    dx=100*np.abs(pdi-mdi)/np.where(pdi+mdi==0,np.nan,pdi+mdi)
    adx=(float(prev.adx)*(ADX_LEN-1)+dx)/ADX_LEN
    out=pd.DataFrame({'datetime':list(sample.index),'pDI_shadow':pdi,'mDI_shadow':mdi,'adx_shadow':adx})
    out['B']=(out.pDI_shadow>out.mDI_shadow)&(float(prev.pDI)<=float(prev.mDI))
    out['B1']=(out.pDI_shadow>20)&(float(prev.pDI)<=20)&(out.pDI_shadow>out.mDI_shadow)
    out['pdi_above20']=(out.pDI_shadow>20)&(out.pDI_shadow>out.mDI_shadow)
    out['slope']=(out.adx_shadow>float(prev.adx))&(out.pDI_shadow>out.mDI_shadow)
    out['blueign']=(out.adx_shadow>float(prev.adx))&(float(prev.adx)<=float(prev2.adx))&(out.pDI_shadow>out.mDI_shadow)
    out['di_spread']=out.pDI_shadow-out.mDI_shadow
    out['adx_slope']=out.adx_shadow-float(prev.adx)
    return out


def choose_trigger(sh, grade):
    if sh.empty: return None
    if grade=='B1': mask=sh['B1']
    elif grade=='PDI20': mask=sh['pdi_above20']
    elif grade=='SLOPE': mask=sh['slope']
    elif grade=='B1_OR_SLOPE': mask=sh['B1'] | sh['slope']
    elif grade=='BLUEIGN': mask=sh['blueign']
    else: mask=sh['blueign']
    c=sh[mask.fillna(False)]
    if len(c): return c.iloc[0]
    return None


def process_symbol(path):
    sym=path.stem.upper(); t0=time.time()
    raw=pd.read_parquet(path); df=mod.standardize_raw(raw); df=df[df.index>=pd.Timestamp('2018-01-01')]
    if len(df)<1000: return pd.DataFrame(),pd.DataFrame(),pd.DataFrame()
    d=mod.daily(df)
    if len(d)<80: return pd.DataFrame(),pd.DataFrame(),pd.DataFrame()
    weekly_ohlc=mod.resample(d,'W-FRI')
    weekly_ha=mod.gate(mod.dmi(mod.heikin(weekly_ohlc)))
    weekly_norm=mod.dmi(weekly_ohlc)
    monthly_ha=mod.gate(mod.dmi(mod.heikin(mod.resample(d,'ME'))))
    weekly_ph,monthly_ph=build_phase_defs(df,d,weekly_ha,monthly_ha,sym)
    ev_times=DAILY_BASE.loc[DAILY_BASE.symbol==sym,'entry_ts'].dropna().sort_values().tolist()
    ev_times=[pd.Timestamp(x) for x in ev_times if pd.Timestamp(x)>=START]
    ev_by_week={}
    for ts in ev_times:
        w=ts.to_period('W-FRI').end_time.normalize(); ev_by_week.setdefault(w,[]).append(ts)
    date_list=list(d.index)
    opens={pd.Timestamp(k):(v.index[0],float(v.open.iloc[0])) for k,v in df.groupby('date',sort=True) if len(v)}
    core=[]
    # one active core at a time per trigger family, not globally; avoids duplicate entries per policy but lets variants be compared.
    active_until={}
    grades=['PDI20','SLOPE','B1_OR_SLOPE','BLUEIGN']
    sample_mins=[5,15,30,60]
    for wi,wl0 in enumerate(weekly_ha.index):
        wl=pd.Timestamp(wl0).normalize()
        if wl<START or wi<2: continue
        prev=weekly_ha.iloc[wi-1]; prev2=weekly_ha.iloc[wi-2]
        if not (np.isfinite(prev.adx) and np.isfinite(prev2.adx) and np.isfinite(prev.trur_rma) and np.isfinite(prev.pDI) and np.isfinite(prev.mDI)): continue
        ws=week_start_from_end(wl)
        pm=monthly_ha.index.searchsorted(ws,side='left')-1
        if not (pm>=0 and bool(monthly_ha.tbc_gate.iloc[pm])): continue
        # weekly birth / detour: prior week should not already be mature ON. This is the same anti-late guard.
        if bool(weekly_ha.tbc_gate.iloc[wi-1]): continue
        if wl not in ev_by_week: continue
        first_lead=min(ev_by_week[wl])
        wk=df[(df.index.normalize()>=ws)&(df.index.normalize()<=wl)]
        if len(wk)<10: continue
        # Weekly normal-orange next-open fallback after this candidate week.
        pos=weekly_norm.index.searchsorted(wl,side='right'); oo=weekly_norm.iloc[pos:pos+80]; oo=oo[oo.orange_ignition.fillna(False)]
        if oo.empty: continue
        orange_w=pd.Timestamp(oo.index[0]).normalize()
        nd=[x for x in date_list if x.normalize()>orange_w]
        if not nd: continue
        fallback_day=pd.Timestamp(nd[0]); fallback_ts,fallback_px=opens.get(fallback_day,(pd.NaT,np.nan))
        if pd.isna(fallback_ts): continue
        for mins in sample_mins:
            sample=sample_week_rows(wk, mins)
            sample=sample[sample.index>=first_lead]
            if sample.empty: continue
            sh=weekly_shadow_values(wk, sample, prev, prev2)
            if sh.empty: continue
            for grade in grades:
                family=f'weekly_detour_{mins}m_{grade}'
                if ws <= active_until.get(family,pd.Timestamp.min):
                    continue
                trig=choose_trigger(sh, grade)
                if trig is None: continue
                det_ts=pd.Timestamp(trig.datetime)
                entry_ts,entry=next_bar_open_after(df,det_ts)
                if pd.isna(entry_ts) or entry_ts>=fallback_ts: continue
                offh,offts=max_minute_high_between(df,entry_ts,fallback_ts)
                offered=offh/entry-1 if entry>0 and np.isfinite(offh) else np.nan
                if not (np.isfinite(offered) and offered>0): continue
                low_sofar=float(wk.loc[:det_ts].low.min()) if len(wk.loc[:det_ts]) else float(wk.low.min())
                risk=max((entry-low_sofar)/entry,0.02)
                sub=df[(df.index>=entry_ts)&(df.index<=fallback_ts)]
                policies={f'{family}__normal_orange':(fallback_ts,fallback_px)}
                # Fast detour v1: first test entry timing/coverage only with clean weekly normal-orange exit.
                # Peak-lock exits are deferred until an entry trigger improves weekly Rel/Off without harming daily/monthly.
                for pol,(exts,expx) in policies.items():
                    real=expx/entry-1
                    core.append({'symbol':sym,'core_policy':pol,'core_family':family,'sample_min':mins,'grade':grade,'core_entry_ts':entry_ts,'core_entry_day':entry_ts.normalize(),'core_exit_ts':exts,'core_exit_day':pd.Timestamp(exts).normalize(),'core_ret_pct':real,'core_risk_pct':risk,'core_R':real/risk if risk>0 else np.nan,'core_offered_mfe_pct':offered,'core_reloff':real/offered if offered else np.nan,'core_peak_ts':offts,'week_label':wl,'first_daily_lead_ts':first_lead,'det_ts':det_ts,'shadow_pDI':float(trig.pDI_shadow),'shadow_mDI':float(trig.mDI_shadow),'shadow_adx':float(trig.adx_shadow),'shadow_adx_slope':float(trig.adx_slope),'shadow_di_spread':float(trig.di_spread)})
                # only one entry per family until its actual normal-orange fallback. Prevents stacking same core family inside same active campaign.
                active_until[family]=fallback_ts
    print(sym,'core rows',len(core),'weekly phases',len(weekly_ph),'monthly phases',len(monthly_ph),'sec',round(time.time()-t0,1),flush=True)
    return pd.DataFrame(core),weekly_ph,monthly_ph


def safe_phase_sums(phases, trades, datecol, retcol, prefix):
    ph=phases.reset_index(drop=True).copy(); ph['phase_id']=np.arange(len(ph))
    ph['phase_start']=pd.to_datetime(ph.phase_start).dt.normalize(); ph['phase_end']=pd.to_datetime(ph.phase_end).dt.normalize()
    if trades is None or len(trades)==0:
        return ph[['phase_id']].assign(**{prefix:0.0})
    tr=trades.copy(); tr[datecol]=pd.to_datetime(tr[datecol]).dt.normalize(); tr[retcol]=pd.to_numeric(tr[retcol],errors='coerce').fillna(0.0)
    vals=[]
    for sym,pgrp in ph.groupby('symbol'):
        tg=tr[tr.symbol==sym]
        if tg.empty:
            vals.extend([(pid,0.0) for pid in pgrp.phase_id]); continue
        dates=tg[datecol].values.astype('datetime64[D]'); rets=tg[retcol].values.astype(float)
        for _,p in pgrp.iterrows():
            st=np.datetime64(p.phase_start.date()); en=np.datetime64(p.phase_end.date())
            vals.append((p.phase_id,float(np.nansum(rets[(dates>=st)&(dates<=en)]))))
    return pd.DataFrame(vals,columns=['phase_id',prefix])


def phase_summary(phases, realized_col):
    x=phases.copy(); x['realized']=x[realized_col].fillna(0.0); x['phase_reloff']=x.realized/x.phase_offered_mfe_pct
    return dict(Phase_N=len(x),RelOff_Sum=float(x.realized.sum()/x.phase_offered_mfe_pct.sum()) if abs(x.phase_offered_mfe_pct.sum())>1e-12 else np.nan,MedianPhaseRelOff=float(x.phase_reloff.median()),PctPhase_GE_0p8=float((x.phase_reloff>=0.8).mean()),PctPhase_GE_1p0=float((x.phase_reloff>=1.0).mean()),SumRealized=float(x.realized.sum()),SumOffered=float(x.phase_offered_mfe_pct.sum()))


def main():
    print('SYMBOLS',SYMBOLS,flush=True)
    core_parts=[]; w_parts=[]; m_parts=[]
    for sym in SYMBOLS:
        p=Path(f'/mnt/data/{sym}.parquet')
        try:
            c,w,m=process_symbol(p)
            if len(c): core_parts.append(c)
            if len(w): w_parts.append(w)
            if len(m): m_parts.append(m)
        except Exception as e:
            print('ERR',sym,e,flush=True)
    core=pd.concat(core_parts,ignore_index=True) if core_parts else pd.DataFrame()
    weekly=pd.concat(w_parts,ignore_index=True) if w_parts else pd.DataFrame()
    monthly=pd.concat(m_parts,ignore_index=True) if m_parts else pd.DataFrame()
    core.to_csv(OUT/'ALL_WEEKLY_DETOUR_INTRADAY_SHADOW_CORE_TRADES.csv',index=False)
    weekly.to_csv(OUT/'WEEKLY_PHASE_DEFS.csv',index=False)
    monthly.to_csv(OUT/'MONTHLY_PHASE_DEFS.csv',index=False)
    # Summarize core only.
    rows=[]
    if len(core):
        for pol,g in core.groupby('core_policy'):
            pr=perf_rets(g.core_R)
            rows.append({'core_policy':pol,'sample_min':int(g.sample_min.iloc[0]),'grade':g.grade.iloc[0],**pr,'Core_RelOff_sum':float(g.core_ret_pct.sum()/g.core_offered_mfe_pct.sum()) if abs(g.core_offered_mfe_pct.sum())>1e-12 else np.nan,'Core_MedianRelOff':float(g.core_reloff.median())})
    pd.DataFrame(rows).sort_values(['Core_RelOff_sum','SQN_down'],ascending=False).to_csv(OUT/'SUMMARY_CORE_ONLY_BY_POLICY.csv',index=False)
    # Combine with established daily booster candidates.
    daily=pd.read_csv(DAILY_EVENT_PATH)
    for c in ['entry_ts','entry_day','exit_ts']:
        daily[c]=pd.to_datetime(daily[c],errors='coerce')
    for c in ['sized_R','sized_ret_pct','R','ret_pct','offered_mfe_pct']:
        daily[c]=pd.to_numeric(daily[c],errors='coerce')
    base=daily[(daily.strategy=='Base practical low-so-far 1%')&(daily.risk_model=='LSF1')].drop_duplicates(['symbol','entry_ts','exit_rule','size_mode','strategy','risk_model']).copy()
    candidates=[('Candidate_A_REL_HOT_prevbull','REL_HOT','shadow_orange_after_prev_bull_5m'),('Candidate_B_REL_MAX_prevbull','REL_MAX','shadow_orange_after_prev_bull_5m'),('Watch_REL_MAX_bullorange','REL_MAX','shadow_bull_orange_5m')]
    core_mults=[0,1,2,3,5,8,10,12,15]
    grid=[]
    # Precompute weekly/monthly phase ids.
    weekly_base=weekly.reset_index(drop=True).copy(); weekly_base['phase_id']=np.arange(len(weekly_base))
    monthly_base=monthly.reset_index(drop=True).copy(); monthly_base['phase_id']=np.arange(len(monthly_base))
    # Candidate base daily rows and rel
    for cname,sm,ex in candidates:
        btr=base[(base.size_mode==sm)&(base.exit_rule==ex)].copy()
        if btr.empty: continue
        daily_pr=perf_rets(btr.sized_R)
        daily_reloff=float(btr.sized_ret_pct.sum()/btr.offered_mfe_pct.sum()) if abs(btr.offered_mfe_pct.sum())>1e-12 else np.nan
        daily_fe10=btr[btr.offered_mfe_pct>=0.10]
        daily_fe20=btr[btr.offered_mfe_pct>=0.20]
        drel={'Daily_RelOff_All':daily_reloff,
              'Daily_RelOff_FE10':float(daily_fe10.sized_ret_pct.sum()/daily_fe10.offered_mfe_pct.sum()) if len(daily_fe10) and abs(daily_fe10.offered_mfe_pct.sum())>1e-12 else np.nan,
              'Daily_RelOff_FE20':float(daily_fe20.sized_ret_pct.sum()/daily_fe20.offered_mfe_pct.sum()) if len(daily_fe20) and abs(daily_fe20.offered_mfe_pct.sum())>1e-12 else np.nan}
        wb=safe_phase_sums(weekly,btr,'entry_day','sized_ret_pct','booster') if len(weekly) else pd.DataFrame()
        mb=safe_phase_sums(monthly,btr,'entry_day','sized_ret_pct','booster') if len(monthly) else pd.DataFrame()
        for pol,gcore in ([('NO_CORE',core.iloc[[]].copy())] + list(core.groupby('core_policy')) if len(core) else [('NO_CORE',core.iloc[[]].copy())]):
            for cm in core_mults:
                if pol=='NO_CORE' and cm!=0: continue
                if pol!='NO_CORE' and cm==0: continue
                core_use=gcore.copy()
                if len(core_use):
                    core_use['core_sized_ret_pct']=core_use.core_ret_pct*cm
                    core_use['core_sized_R']=core_use.core_R*cm
                # combined R stream: daily trades + core trades sorted by entry time
                rr=[]
                ds=btr[['entry_ts','sized_R']].rename(columns={'entry_ts':'ts','sized_R':'R'})
                rr.append(ds)
                if len(core_use):
                    cs=core_use[['core_entry_ts','core_sized_R']].rename(columns={'core_entry_ts':'ts','core_sized_R':'R'})
                    rr.append(cs)
                rr=pd.concat(rr,ignore_index=True); rr['ts']=pd.to_datetime(rr.ts); rr=rr.sort_values('ts')
                pr=perf_rets(rr.R)
                # phase rel/off combined
                ww=weekly_base.copy()
                if len(ww):
                    ww=ww.merge(wb,on='phase_id',how='left'); ww['booster']=ww.booster.fillna(0.0)
                    if len(core_use): wc=safe_phase_sums(weekly,core_use,'core_entry_day','core_sized_ret_pct','core')
                    else: wc=weekly_base[['phase_id']].assign(core=0.0)
                    ww=ww.merge(wc,on='phase_id',how='left'); ww['core']=ww.core.fillna(0.0); ww['total']=ww.booster+ww.core
                    ws=phase_summary(ww,'total')
                else: ws={}
                mm=monthly_base.copy()
                if len(mm):
                    mm=mm.merge(mb,on='phase_id',how='left'); mm['booster']=mm.booster.fillna(0.0)
                    if len(core_use): mc=safe_phase_sums(monthly,core_use,'core_entry_day','core_sized_ret_pct','core')
                    else: mc=monthly_base[['phase_id']].assign(core=0.0)
                    mm=mm.merge(mc,on='phase_id',how='left'); mm['core']=mm.core.fillna(0.0); mm['total']=mm.booster+mm.core
                    ms=phase_summary(mm,'total')
                else: ms={}
                row={'candidate':cname,'daily_size_mode':sm,'daily_exit_rule':ex,'core_policy':pol,'core_mult':cm,**drel,**pr,
                     'Weekly_RelOff':ws.get('RelOff_Sum',np.nan),'Weekly_MedianPhaseRelOff':ws.get('MedianPhaseRelOff',np.nan),'Weekly_PctPhase_GE_0p8':ws.get('PctPhase_GE_0p8',np.nan),
                     'Monthly_RelOff':ms.get('RelOff_Sum',np.nan),'Monthly_MedianPhaseRelOff':ms.get('MedianPhaseRelOff',np.nan),'Monthly_PctPhase_GE_0p8':ms.get('PctPhase_GE_0p8',np.nan)}
                # guardrail objective: weekly + monthly + daily + SQN, penalty for damaging daily/monthly vs frozen zones.
                row['Guard_OK']=(row['Daily_RelOff_All']>=0.75) and (row['Monthly_RelOff']>=0.75) and (row['SQN_down']>=12)
                row['Objective']= (row.get('Weekly_RelOff',0) if pd.notna(row.get('Weekly_RelOff',np.nan)) else 0)*2.5 + (row.get('Monthly_RelOff',0) if pd.notna(row.get('Monthly_RelOff',np.nan)) else 0)*1.0 + row['Daily_RelOff_All']*1.0 + min(row['SQN_down'],20)/20.0
                grid.append(row)
    grid=pd.DataFrame(grid)
    if len(grid):
        grid=grid.sort_values(['Guard_OK','Objective','Weekly_RelOff'],ascending=[False,False,False])
    grid.to_csv(OUT/'SUMMARY_WEEKLY_DETOUR_INTRADAY_SHADOW_GRID.csv',index=False)
    # Save top phase details for best guarded and best weekly regardless.
    if len(grid):
        for name,sub in [('best_guard',grid[grid.Guard_OK].head(1)),('best_weekly',grid.sort_values('Weekly_RelOff',ascending=False).head(1))]:
            if len(sub)==0: continue
            r=sub.iloc[0]
            cname,sm,ex,pol,cm=r.candidate,r.daily_size_mode,r.daily_exit_rule,r.core_policy,r.core_mult
            btr=base[(base.size_mode==sm)&(base.exit_rule==ex)].copy()
            wb=safe_phase_sums(weekly,btr,'entry_day','sized_ret_pct','booster')
            mb=safe_phase_sums(monthly,btr,'entry_day','sized_ret_pct','booster')
            core_use=core[core.core_policy==pol].copy() if pol!='NO_CORE' else core.iloc[[]].copy()
            if len(core_use):
                core_use['core_sized_ret_pct']=core_use.core_ret_pct*cm
                wc=safe_phase_sums(weekly,core_use,'core_entry_day','core_sized_ret_pct','core')
                mc=safe_phase_sums(monthly,core_use,'core_entry_day','core_sized_ret_pct','core')
            else:
                wc=weekly_base[['phase_id']].assign(core=0.0); mc=monthly_base[['phase_id']].assign(core=0.0)
            ww=weekly_base.copy().merge(wb,on='phase_id',how='left').merge(wc,on='phase_id',how='left')
            ww[['booster','core']]=ww[['booster','core']].fillna(0); ww['total']=ww.booster+ww.core; ww['phase_reloff']=ww.total/ww.phase_offered_mfe_pct
            mm=monthly_base.copy().merge(mb,on='phase_id',how='left').merge(mc,on='phase_id',how='left')
            mm[['booster','core']]=mm[['booster','core']].fillna(0); mm['total']=mm.booster+mm.core; mm['phase_reloff']=mm.total/mm.phase_offered_mfe_pct
            ww.to_csv(OUT/f'WEEKLY_PHASE_DETAILS_{name}.csv',index=False)
            mm.to_csv(OUT/f'MONTHLY_PHASE_DETAILS_{name}.csv',index=False)
    # Report
    rep=[]
    rep.append('# Weekly Detour Intraday Shadow v1\n')
    rep.append(f'Symbols: {SYMBOLS}\n')
    rep.append('This run keeps the frozen daily booster untouched and tests 5m/15m/30m/60m developing-weekly shadow campaign-core entries using PDI20, SLOPE, B1_OR_SLOPE, and BLUEIGN grades.\n')
    if len(grid):
        rep.append('\n## Top guarded rows\n')
        rep.append(grid[grid.Guard_OK].head(10)[['candidate','core_policy','core_mult','Daily_RelOff_All','Weekly_RelOff','Monthly_RelOff','AvgR','PF','SQN_down','MaxDD_R','Calmar_R','Sharpe','Sortino','Objective']].to_markdown(index=False))
        rep.append('\n\n## Top weekly rows regardless of monthly guard\n')
        rep.append(grid.sort_values('Weekly_RelOff',ascending=False).head(10)[['candidate','core_policy','core_mult','Daily_RelOff_All','Weekly_RelOff','Monthly_RelOff','AvgR','PF','SQN_down','MaxDD_R','Calmar_R','Sharpe','Sortino','Objective']].to_markdown(index=False))
    (OUT/'REPORT.md').write_text('\n'.join(rep),encoding='utf-8')
    zpath=Path('/mnt/data/weekly_detour_intraday_shadow_v1_outputs.zip')
    with zipfile.ZipFile(zpath,'w',zipfile.ZIP_DEFLATED) as z:
        for f in OUT.rglob('*'):
            if f.is_file(): z.write(f,arcname='weekly_detour_intraday_shadow_v1_outputs/'+f.name)
    print('DONE',zpath,'core',len(core),'weekly',len(weekly),'monthly',len(monthly),'grid',len(grid),flush=True)

if __name__=='__main__':
    main()
