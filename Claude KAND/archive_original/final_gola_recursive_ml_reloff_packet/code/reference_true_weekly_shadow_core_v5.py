import importlib.util, pandas as pd, numpy as np, time, zipfile, json
from pathlib import Path
spec=importlib.util.spec_from_file_location('runner','/mnt/data/prefork_shadow_orange_no_lookahead_one_stop_ALL_VARIANTS.py')
mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
mod.WARM=pd.Timestamp('2018-01-01')
OUT=Path('/mnt/data/gola_true_weekly_shadow_core_fast_v5_outputs'); OUT.mkdir(exist_ok=True)
DMI_LEN=mod.DMI_LEN; ADX_LEN=mod.ADX_LEN; START=pd.Timestamp('2020-01-01')
SYMBOLS=['AAOI','AAPL','ACB','ACLS','AMD','BULL','COKE','DNTH','GLOW','GOOG','INTC','MARA','NTAP','OKLO','TSLA']
DAILY_EVENT_PATH=Path('/mnt/data/gola_recursive_ml_core_freeze_combined_outputs/ALL_DAILY_BOOSTER_OOFML_SIZED.csv')
_DAILY_EVT=None

def get_daily_event_times():
    global _DAILY_EVT
    if _DAILY_EVT is None:
        cols=['symbol','entry_ts','strategy','exit_rule','size_mode','risk_model']
        ev=pd.read_csv(DAILY_EVENT_PATH,usecols=cols)
        ev=ev[(ev.strategy=='Base practical low-so-far 1%')&(ev.exit_rule=='shadow_orange_any_5m')&(ev.size_mode=='FLAT')&(ev.risk_model=='LSF1')]
        ev['entry_ts']=pd.to_datetime(ev.entry_ts)
        _DAILY_EVT={s: sorted(pd.Timestamp(x) for x in g.entry_ts.dropna().unique()) for s,g in ev.groupby('symbol')}
    return _DAILY_EVT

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
    r=np.asarray(pd.Series(r).dropna().values,float)
    if len(r)==0: return dict(N=0,Sum=np.nan,Avg=np.nan,Median=np.nan,WR=np.nan,PF=np.nan,MaxDD=np.nan,SQN_down=np.nan,Sharpe=np.nan,Sortino=np.nan,Calmar=np.nan)
    w=r[r>0]; l=r[r<0]; cum=np.cumsum(r); peak=np.maximum.accumulate(np.r_[0,cum])[:-1]; dd=float(np.max(peak-cum)) if len(cum) else 0
    down=np.minimum(r,0); ddv=np.sqrt(np.mean(down*down)); std=np.std(r,ddof=1) if len(r)>1 else np.nan; mean=float(np.mean(r))
    return dict(N=len(r),Sum=float(np.sum(r)),Avg=mean,Median=float(np.median(r)),WR=float((r>0).mean()),PF=float(w.sum()/abs(l.sum())) if len(l) and abs(l.sum())>1e-12 else np.inf,MaxDD=dd,SQN_down=float(mean/ddv*np.sqrt(len(r))) if ddv>1e-12 else np.inf,Sharpe=float(mean/std*np.sqrt(len(r))) if std and std>1e-12 else np.nan,Sortino=float(mean/ddv*np.sqrt(len(r))) if ddv>1e-12 else np.inf,Calmar=float(np.sum(r)/dd) if dd>1e-12 else np.inf)

def build_phase_defs(df,d,weekly_ha,monthly_ha,sym):
    wrows=[]; gates=weekly_ha.tbc_gate.fillna(False).astype(bool).values; idx=list(weekly_ha.index); i=0
    while i<len(idx):
        if not gates[i]: i+=1; continue
        st=idx[i].normalize(); j=i
        while j+1<len(idx) and gates[j+1]: j+=1
        en=idx[j].normalize()
        if en>=START:
            ds=d[(d.index>=st)&(d.index<=en)]
            if len(ds):
                entry=float(ds.open.iloc[0]); h,ht=max_daily_high_between(d,st,en); off=h/entry-1 if entry>0 and np.isfinite(h) else np.nan
                if np.isfinite(off) and off>0: wrows.append({'symbol':sym,'phase_start':st,'phase_end':en,'phase_offered_mfe_pct':off,'phase_peak_day':ht})
        i=j+1
    mrows=[]; gates=monthly_ha.tbc_gate.fillna(False).astype(bool).values; idx=list(monthly_ha.index); i=0
    while i<len(idx):
        if not gates[i]: i+=1; continue
        st=idx[i].normalize(); j=i
        while j+1<len(idx) and gates[j+1]: j+=1
        en=idx[j].normalize()
        if en>=START:
            ds=d[(d.index>=st)&(d.index<=en)]
            if len(ds):
                entry=float(ds.open.iloc[0]); h,ht=max_daily_high_between(d,st,en); off=h/entry-1 if entry>0 and np.isfinite(h) else np.nan
                if np.isfinite(off) and off>0: mrows.append({'symbol':sym,'phase_start':st,'phase_end':en,'phase_offered_mfe_pct':off,'phase_peak_day':ht})
        i=j+1
    return pd.DataFrame(wrows),pd.DataFrame(mrows)

def process_core(path):
    sym=path.stem.upper(); t0=time.time()
    raw=pd.read_parquet(path); df=mod.standardize_raw(raw); df=df[df.index>=pd.Timestamp('2018-01-01')]
    if len(df)<1000: return pd.DataFrame(),pd.DataFrame(),pd.DataFrame()
    d=mod.daily(df)
    if len(d)<80: return pd.DataFrame(),pd.DataFrame(),pd.DataFrame()
    weekly_ohlc=mod.resample(d,'W-FRI'); weekly_ha=mod.gate(mod.dmi(mod.heikin(weekly_ohlc))); weekly_norm=mod.dmi(weekly_ohlc); monthly_ha=mod.gate(mod.dmi(mod.heikin(mod.resample(d,'ME')))); daily_ha=mod.dmi(mod.heikin(d))
    daily_ha['B1']=(daily_ha.pDI>20)&(daily_ha.pDI.shift(1)<=20)&(daily_ha.pDI>daily_ha.mDI)
    weekly_ph,monthly_ph=build_phase_defs(df,d,weekly_ha,monthly_ha,sym)
    ev_times=get_daily_event_times().get(sym,[])
    ev_times=[x for x in ev_times if x>=START]
    ev_by_week={}
    for ts in ev_times:
        w=ts.to_period('W-FRI').end_time.normalize(); ev_by_week.setdefault(w,[]).append(ts)
    date_list=list(d.index); opens={pd.Timestamp(k):(v.index[0],float(v.open.iloc[0])) for k,v in df.groupby('date',sort=True) if len(v)}
    core=[]; in_core_until=pd.Timestamp.min
    for wi,wl in enumerate(weekly_ha.index):
        wl=pd.Timestamp(wl).normalize()
        if wl<START or wi<2: continue
        prev=weekly_ha.iloc[wi-1]; prev2=weekly_ha.iloc[wi-2]
        if not (np.isfinite(prev.adx) and np.isfinite(prev2.adx) and np.isfinite(prev.trur_rma)): continue
        ws=week_start_from_end(wl)
        pm=monthly_ha.index.searchsorted(ws,side='left')-1
        if not (pm>=0 and bool(monthly_ha.tbc_gate.iloc[pm])): continue
        if bool(weekly_ha.tbc_gate.iloc[wi-1]): continue
        if ws<=in_core_until: continue
        if wl not in ev_by_week: continue  # require daily shadow-blue lead in same week
        # candidate week minute rows, sample every 5th session minute
        wk=df[(df.index.normalize()>=ws)&(df.index.normalize()<=wl)]
        if len(wk)<5: continue
        sample=wk.iloc[np.arange(4,len(wk),5)]
        if sample.empty: continue
        # only evaluate after first daily lead in that week
        first_lead=min(ev_by_week[wl])
        sample=sample[sample.index>=first_lead]
        if sample.empty: continue
        rh=sample.high.cummax().to_numpy(float); rl=sample.low.cummin().to_numpy(float); rc=sample.close.to_numpy(float); ro=float(wk.open.iloc[0])
        # actually cum high/low should include week-to-date before first sampled after lead; recompute using wk through each sample via cumulative on all then select locations
        all_rh=wk.high.cummax(); all_rl=wk.low.cummin(); rh=all_rh.reindex(sample.index).to_numpy(float); rl=all_rl.reindex(sample.index).to_numpy(float)
        ho=(float(prev.open)+float(prev.close))/2; hc=(ro+rh+rl+rc)/4; h=np.maximum.reduce([rh,np.full_like(rh,ho),hc]); l=np.minimum.reduce([rl,np.full_like(rl,ho),hc])
        up=h-float(prev.high); dn=float(prev.low)-l; pdm=np.where((up>dn)&(up>0),up,0.0); mdm=np.where((dn>up)&(dn>0),dn,0.0); tr=np.maximum.reduce([h-l,np.abs(h-float(prev.close)),np.abs(l-float(prev.close))])
        trur=(float(prev.trur_rma)*(DMI_LEN-1)+tr)/DMI_LEN; pr=(float(prev.plusDM_rma)*(DMI_LEN-1)+pdm)/DMI_LEN; mr=(float(prev.minusDM_rma)*(DMI_LEN-1)+mdm)/DMI_LEN; pdi=100*pr/np.where(trur==0,np.nan,trur); mdi=100*mr/np.where(trur==0,np.nan,trur); dx=100*np.abs(pdi-mdi)/np.where(pdi+mdi==0,np.nan,pdi+mdi); adx=(float(prev.adx)*(ADX_LEN-1)+dx)/ADX_LEN
        ok=np.where((adx>float(prev.adx))&(float(prev.adx)<=float(prev2.adx))&(pdi>mdi))[0]
        if len(ok)==0: continue
        det_ts=pd.Timestamp(sample.index[ok[0]])
        entry_ts,entry=next_bar_open_after(df,det_ts)
        if pd.isna(entry_ts): continue
        pos=weekly_norm.index.searchsorted(wl,side='right'); oo=weekly_norm.iloc[pos:pos+80]; oo=oo[oo.orange_ignition.fillna(False)]
        if oo.empty: continue
        orange_w=pd.Timestamp(oo.index[0]).normalize(); nd=[x for x in date_list if x.normalize()>orange_w]
        if not nd: continue
        fallback_day=pd.Timestamp(nd[0]); fallback_ts,fallback_px=opens.get(fallback_day,(pd.NaT,np.nan))
        if pd.isna(fallback_ts) or fallback_ts<=entry_ts: continue
        offh,offts=max_minute_high_between(df,entry_ts,fallback_ts); offered=offh/entry-1 if entry>0 and np.isfinite(offh) else np.nan
        if not (np.isfinite(offered) and offered>0): continue
        low_sofar=float(wk.loc[:det_ts].low.min()) if len(wk.loc[:det_ts]) else float(wk.low.min())
        risk=max((entry-low_sofar)/entry,0.02)
        sub=df[(df.index>=entry_ts)&(df.index<=fallback_ts)]
        policies={'core_weekly_normal_orange_next_open':(fallback_ts,fallback_px)}
        for arm,ret in [(0.05,0.50),(0.10,0.50),(0.10,0.60),(0.10,0.70),(0.15,0.60),(0.20,0.60),(0.20,0.70)]:
            peak=0.0; extts=fallback_ts; expx=fallback_px; armed=False
            for k,row in sub.iterrows():
                p_ret=row.high/entry-1
                if p_ret>peak: peak=float(p_ret)
                if peak>=arm: armed=True
                cur=row.close/entry-1
                if armed and cur<=ret*peak:
                    et,px=next_bar_open_after(df,k)
                    if not pd.isna(et): extts,expx=et,px
                    break
            policies[f'core_peak_arm{int(arm*100)}_retain{int(ret*100)}']=(extts,expx)
        for pol,(exts,expx) in policies.items():
            real=expx/entry-1
            core.append({'symbol':sym,'core_policy':pol,'core_entry_ts':entry_ts,'core_entry_day':entry_ts.normalize(),'core_exit_ts':exts,'core_exit_day':pd.Timestamp(exts).normalize(),'core_ret_pct':real,'core_risk_pct':risk,'core_R':real/risk if risk>0 else np.nan,'core_offered_mfe_pct':offered,'core_reloff':real/offered if offered else np.nan,'core_peak_ts':offts,'week_label':wl})
        in_core_until=fallback_ts
    print(sym,'core',len(core),'wph',len(weekly_ph),'mph',len(monthly_ph),'sec',round(time.time()-t0,1),flush=True)
    return pd.DataFrame(core),weekly_ph,monthly_ph

if __name__=='__main__':
    parts=[]; wps=[]; mps=[]
    for sym in SYMBOLS:
        p=Path(f'/mnt/data/{sym}.parquet')
        if not p.exists(): continue
        try:
            c,w,m=process_core(p)
            if len(c): parts.append(c)
            if len(w): wps.append(w)
            if len(m): mps.append(m)
        except Exception as e:
            print('ERR',sym,e,flush=True)
    core=pd.concat(parts,ignore_index=True) if parts else pd.DataFrame(); wp=pd.concat(wps,ignore_index=True) if wps else pd.DataFrame(); mp=pd.concat(mps,ignore_index=True) if mps else pd.DataFrame()
    core.to_csv(OUT/'ALL_TRUE_GOLA_RECURSIVE_WEEKLY_SHADOW_CORE.csv',index=False); wp.to_csv(OUT/'WEEKLY_PHASE_DEFS.csv',index=False); mp.to_csv(OUT/'MONTHLY_PHASE_DEFS.csv',index=False)
    rows=[]
    if len(core):
        for pol,g in core.groupby('core_policy'):
            pr=perf_rets(g.core_R); rows.append({'core_policy':pol,'N':pr['N'],'SumR':pr['Sum'],'AvgR':pr['Avg'],'MedianR':pr['Median'],'PF':pr['PF'],'MaxDD_R':pr['MaxDD'],'SQN_down':pr['SQN_down'],'Sharpe':pr['Sharpe'],'Sortino':pr['Sortino'],'Calmar_R':pr['Calmar'],'RelOff_sum':g.core_ret_pct.sum()/g.core_offered_mfe_pct.sum() if g.core_offered_mfe_pct.sum()!=0 else np.nan,'MedianRelOff':g.core_reloff.median()})
    pd.DataFrame(rows).sort_values('RelOff_sum',ascending=False).to_csv(OUT/'SUMMARY_CORE_ONLY.csv',index=False)
    z='/mnt/data/gola_true_weekly_shadow_core_fast_v5_outputs.zip'
    with zipfile.ZipFile(z,'w',zipfile.ZIP_DEFLATED) as zz:
        for f in OUT.rglob('*'): zz.write(f,arcname='gola_true_weekly_shadow_core_fast_v5_outputs/'+f.name)
    print('DONE',z,'core',len(core),'wp',len(wp),'mp',len(mp),flush=True)
