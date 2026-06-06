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

import importlib.util, pandas as pd, numpy as np, time
from pathlib import Path
mod.START=pd.Timestamp('2020-01-01'); mod.WARM=pd.Timestamp('2018-01-01')
START=mod.START

def next_open_idx(index,ts):
    i=index.searchsorted(pd.Timestamp(ts),side='right')
    return None if i>=len(index) else int(i)

def max_high_between(df,start_ts,end_ts):
    lo=df.index.searchsorted(pd.Timestamp(start_ts),side='left'); hi=df.index.searchsorted(pd.Timestamp(end_ts),side='right')
    if hi<=lo: return np.nan,pd.NaT
    s=df.high.iloc[lo:hi]
    if s.empty: return np.nan,pd.NaT
    j=s.idxmax(); return float(s.loc[j]),pd.Timestamp(j)

def process_fast(path):
    sym=Path(path).stem.upper(); t0=time.time()
    raw=pd.read_parquet(path); df=mod.standardize_raw(raw)
    print(sym,'std',len(df),'sec',time.time()-t0, flush=True)
    if len(df)<1000: return pd.DataFrame()
    idx=df.index; d=mod.daily(df)
    pc=d.close.shift(1); tr=pd.concat([(d.high-d.low).abs(),(d.high-pc).abs(),(d.low-pc).abs()],axis=1).max(axis=1)
    d['ATR14_prev']=tr.rolling(14,min_periods=5).mean().shift(1); d['avg_range20_prev']=(d.high-d.low).rolling(20,min_periods=5).mean().shift(1); d['prev_high10']=d.high.rolling(10,min_periods=2).max().shift(1); d['prev_high20']=d.high.rolling(20,min_periods=5).max().shift(1); d['avg_vol20_prev']=d.volume.rolling(20,min_periods=5).mean().shift(1); d['prior_range_pct']=((d.high-d.low)/d.close).shift(1); d['gap_pct']=d.open/d.close.shift(1)
    ha=mod.dmi(mod.heikin(d)); norm=mod.dmi(d); weekly=mod.gate(mod.dmi(mod.heikin(mod.resample(d,'W-FRI')))); monthly=mod.gate(mod.dmi(mod.heikin(mod.resample(d,'ME'))));
    h2=mod.enrich_tf(mod.resample(df,'2h')); h2ha=mod.enrich_tf(mod.heikin(mod.resample(df,'2h')))
    groups={pd.Timestamp(k):v for k,v in df.groupby('date',sort=True)}; date_list=list(d.index); date_arr=np.array(date_list,dtype='datetime64[ns]'); opens={pd.Timestamp(k):(v.index[0],float(v.open.iloc[0])) for k,v in groups.items() if len(v)}
    sha_cache={}; sn_cache={}
    def get_sha(date):
        if date not in sha_cache:
            sha_cache[date]=mod.shadow_day(groups.get(date),ha,date,True) if date in groups else pd.DataFrame()
        return sha_cache[date]
    def get_sn(date):
        if date not in sn_cache:
            sn_cache[date]=mod.shadow_day(groups.get(date),norm,date,False) if date in groups else pd.DataFrame()
        return sn_cache[date]
    rows=[]
    dates=[x for x in date_list if x>=START]
    for k,date in enumerate(dates):
        pw=weekly.index.searchsorted(date,side='left')-1; pm=monthly.index.searchsorted(date,side='left')-1
        if not ((pw>=0 and bool(weekly.tbc_gate.iloc[pw])) or (pm>=0 and bool(monthly.tbc_gate.iloc[pm]))): continue
        sha=get_sha(date)
        if sha.empty: continue
        cc=sha[sha.blue_ign]
        if cc.empty: continue
        er=cc.iloc[0]; det=pd.Timestamp(er.datetime); ei=next_open_idx(idx,det)
        if ei is None: continue
        entry_ts=idx[ei]; entry=float(df.open.iloc[ei])
        pos=norm.index.searchsorted(date,side='right'); oo=norm.iloc[pos:pos+180]; oo=oo[oo.orange_ignition.fillna(False)]
        if oo.empty: continue
        orange_date=pd.Timestamp(oo.index[0]); nd_pos=np.searchsorted(date_arr,np.datetime64(orange_date),side='right')
        if nd_pos>=len(date_list): continue
        fallback_day=pd.Timestamp(date_list[nd_pos]); fallback_ts,fallback_px=opens.get(fallback_day,(None,np.nan))
        if fallback_ts is None or fallback_ts<=entry_ts: continue
        # scan normal shadow after prev bull
        exit_ts={}
        for col in ['orange_any','orange_after_prev_bull']:
            found=pd.NaT
            sp=np.searchsorted(date_arr,np.datetime64(date),side='left'); ep=min(len(date_list),sp+180)
            for dd in date_list[sp:ep]:
                sn=get_sn(pd.Timestamp(dd))
                if sn.empty: continue
                if pd.Timestamp(dd)==pd.Timestamp(date): sn=sn[sn.datetime>=entry_ts]
                if sn.empty: continue
                c=sn[sn[col]]
                if len(c): found=pd.Timestamp(c.iloc[0].datetime); break
            exit_ts[col]=found
        low_sf=float(er.real_low_sofar); high_sf=float(er.real_high_sofar); close_sf=float(er.real_close); rng=max(high_sf-low_sf,1e-12)
        avg=d.loc[date,'avg_range20_prev']; rr=rng/avg if np.isfinite(avg) and avg>0 else 0
        cl=(close_sf-low_sf)/rng; prevh10=d.loc[date,'prev_high10']; prevh20=d.loc[date,'prev_high20']; avgvol=d.loc[date,'avg_vol20_prev']; mins=(det.hour*60+det.minute)-(9*60+30); tf=max(1,mins+1)/390; volratio=(float(er.cum_volume)/avgvol/tf) if np.isfinite(avgvol) and avgvol>0 else 0
        risk_lsf1=max((entry-low_sf)/entry,.01)
        sn=get_sn(date); normal_align=False
        if not sn.empty:
            tmp=sn[sn.datetime<=det]; normal_align=bool(len(tmp) and tmp.iloc[-1].bull_blue)
        p2=h2.index.searchsorted(entry_ts,side='left')-1; align2h_ha_norm=align2h_ha=False; h2f={'h2_di_spread':0,'h2_adx_slope':0,'h2_adx':0,'h2_wt_diff':0,'h2_rsi14':50,'h2_occ':0,'h2_cci20':0}
        if p2>=1:
            a,ap=h2.iloc[p2],h2.iloc[p2-1]; ah,ahp=h2ha.iloc[p2],h2ha.iloc[p2-1]
            align2h_ha=bool(ah.pDI>ah.mDI and ah.adx>ahp.adx); align2h_ha_norm=bool(align2h_ha and a.pDI>a.mDI and a.adx>ap.adx)
            h2f={'h2_di_spread':float(a.pDI-a.mDI) if np.isfinite(a.pDI) else 0,'h2_adx_slope':float(a.adx-ap.adx) if np.isfinite(a.adx) and np.isfinite(ap.adx) else 0,'h2_adx':float(a.adx) if np.isfinite(a.adx) else 0,'h2_wt_diff':float(a.wt_diff) if np.isfinite(a.wt_diff) else 0,'h2_rsi14':float(a.rsi14) if np.isfinite(a.rsi14) else 50,'h2_occ':float(a.occ) if np.isfinite(a.occ) else 0,'h2_cci20':float(a.cci20) if np.isfinite(a.cci20) else 0}
        feats={'range_exp_1p2':int(rr>=1.2),'range_exp_1p5':int(rr>=1.5),'range_exp_2p0':int(rr>=2),'close_top30':int(cl>=.7),'close_top20':int(cl>=.8),'align2h_ha_norm':int(align2h_ha_norm),'align2h_ha':int(align2h_ha),'break10':int(np.isfinite(prevh10) and high_sf>prevh10),'break20':int(np.isfinite(prevh20) and high_sf>prevh20),'normal_align':int(normal_align),'vol_pace_1p2':int(volratio>=1.2),'vol_pace_1p5':int(volratio>=1.5)}
        fuel=sum(feats.values()); core=feats['range_exp_1p2']+feats['close_top30']+feats['normal_align']+feats['vol_pace_1p2']; struct=feats['align2h_ha_norm']+feats['break10']+feats['break20']+feats['normal_align']
        offered_high,offered_ts=max_high_between(df,entry_ts,fallback_ts); offered=offered_high/entry-1 if np.isfinite(offered_high) and entry>0 else np.nan
        if not np.isfinite(offered): continue
        common={'symbol':sym,'entry_day':date,'det_ts':det,'entry_ts':entry_ts,'entry_price':entry,'orange_date':orange_date,'fallback_exit_ts':fallback_ts,'fallback_exit_price':fallback_px,'offered_mfe_pct':offered,'offered_peak_ts':offered_ts,'risk_lsf1':risk_lsf1,'risk_lsf2':max((entry-low_sf)/entry,.02),'range_ratio_sofar':rr,'close_loc':cl,'vol_pace_ratio':volratio,'shadow_adx_slope':float(er.shadow_adx_slope),'shadow_di_spread':float(er.shadow_di_spread),'shadow_adx':float(er.adx_shadow),'shadow_pdi':float(er.pDI_shadow),'shadow_mdi':float(er.mDI_shadow),'fuel_count':fuel,'core_fuel_count':core,'structure_count':struct,'close_loc_x_range':cl*feats['range_exp_1p2'],'close_loc_x_fuel':cl*fuel,'gap_pct':float(d.loc[date,'gap_pct']) if np.isfinite(d.loc[date,'gap_pct']) else 0,'time_frac':tf,'prior_atr_pct':float(d.loc[date,'ATR14_prev']/entry) if np.isfinite(d.loc[date,'ATR14_prev']) else 0,'prior_range_pct':float(d.loc[date,'prior_range_pct']) if np.isfinite(d.loc[date,'prior_range_pct']) else 0,**feats,**h2f}
        for rule,key in [('shadow_orange_any_5m','orange_any'),('shadow_orange_after_prev_bull_5m','orange_after_prev_bull'),('confirmed_orange_next_open',None)]:
            ts=exit_ts[key] if key else fallback_ts
            if pd.isna(ts) or ts<=entry_ts or ts>fallback_ts:
                actual_ts=fallback_ts; px=fallback_px
            elif key:
                xi=next_open_idx(idx,ts)
                if xi is None: continue
                actual_ts=idx[xi]; px=float(df.open.iloc[xi])
            else:
                actual_ts=fallback_ts; px=fallback_px
            ret=px/entry-1
            rows.append({**common,'exit_rule':rule,'risk_model':'LSF1','risk_pct':risk_lsf1,'exit_ts':actual_ts,'exit_price':px,'ret_pct':ret,'R':ret/risk_lsf1,'capture_ratio':ret/offered if offered>0 else np.nan,'giveback_pct':offered-ret,'used_fallback_for_shadow':bool(actual_ts==fallback_ts and key)})
    print(sym,'done rows',len(rows),'sec',time.time()-t0, flush=True)
    return pd.DataFrame(rows)

if __name__=='__main__':
    import sys
    for sym in sys.argv[1:]:
        df=process_fast(Path(f'/mnt/data/{sym}.parquet'))
        df.to_csv(f'/mnt/data/{sym}_fast_daily_booster.csv',index=False)
