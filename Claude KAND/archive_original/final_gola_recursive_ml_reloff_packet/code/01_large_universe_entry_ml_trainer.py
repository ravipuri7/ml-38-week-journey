import zipfile, os, re, time, warnings, glob, json
from pathlib import Path
warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
import joblib

# ============================= CONFIG =============================
PARQUET_DIR = Path(r'E:\US Data Parquet\stock\full\1min')
OUTPUT_ROOT = Path(r'C:\Users\ravin\OneDrive\Desktop\00_Best_Ever_QullaBEE\New ML Run')
RUN_NAME = 'PreFork_ShadowOrange_EntryML_NoLookahead'
TICKER_START = 0
TICKER_LIMIT = None   # None = full universe. Set 100 etc for smoke.
PARQUET_GLOB = '*.parquet'
RECURSIVE_PARQUET_SEARCH = False
USE_CACHE = True
REPROCESS_EXISTING_CACHE = False
BASE = PARQUET_DIR
OUT = OUTPUT_ROOT / RUN_NAME
CACHE_DIR = OUT / 'per_ticker_cache'
MODEL_VAL_DIR = OUT / 'frozen_models_VALIDATION'
MODEL_FINAL_DIR = OUT / 'frozen_models_FINAL'
OUT.mkdir(parents=True, exist_ok=True); CACHE_DIR.mkdir(parents=True, exist_ok=True)
MODEL_VAL_DIR.mkdir(parents=True, exist_ok=True); MODEL_FINAL_DIR.mkdir(parents=True, exist_ok=True)
START = pd.Timestamp('2020-01-01')
WARM = pd.Timestamp('2018-01-01')
DMI_LEN=14; ADX_LEN=5; DI_THRESH=20.0; SAMPLE_MIN=5; MAX_SCAN_DAYS=180
HOLDOUT_FRAC=0.35; SEED=42
SIZE_PRESETS={
 'FLAT': {'Tiny risk high':1.0,'Normal/base':1.0,'Real FE high':1.0,'Monster FE high':1.0},
 'CURRENT': {'Tiny risk high':0.25,'Normal/base':1.0,'Real FE high':3.0,'Monster FE high':5.0},
 'S': {'Tiny risk high':0.0,'Normal/base':1.25,'Real FE high':4.0,'Monster FE high':8.0},
 'RA': {'Tiny risk high':0.0,'Normal/base':0.75,'Real FE high':3.5,'Monster FE high':7.0},
}
FEATURES=['risk_lsf1','range_ratio_sofar','close_loc','vol_pace_ratio','shadow_adx_slope','shadow_di_spread','shadow_adx','shadow_pdi','shadow_mdi','fuel_count','core_fuel_count','structure_count','close_loc_x_range','close_loc_x_fuel','range_exp_1p2','range_exp_1p5','range_exp_2p0','close_top30','close_top20','align2h_ha_norm','align2h_ha','break10','break20','normal_align','vol_pace_1p2','vol_pace_1p5','gap_pct','time_frac','prior_atr_pct','prior_range_pct','h2_di_spread','h2_adx_slope','h2_adx','h2_wt_diff','h2_rsi14','h2_occ','h2_cci20']

def log(s): print(s, flush=True)

def extract_zip():
    # No zip extraction in the local large-universe trainer.
    return

def standardize_raw(raw):
    cols={str(c).lower():c for c in raw.columns}; dt=None
    for cand in ['datetime','date','timestamp','time','dt']:
        if cand in cols: dt=cols[cand]; break
    if dt is None:
        raw=raw.reset_index(); cols={str(c).lower():c for c in raw.columns}
        for cand in ['datetime','date','timestamp','time','dt','index']:
            if cand in cols: dt=cols[cand]; break
    ren={}
    for s in ['open','high','low','close','volume']:
        if s in cols: ren[cols[s]]=s
        elif s.capitalize() in raw.columns: ren[s.capitalize()]=s
    if dt: ren[dt]='datetime'
    df=raw.rename(columns=ren).copy()
    if 'volume' not in df: df['volume']=0.0
    need=['datetime','open','high','low','close','volume']
    miss=[c for c in need if c not in df]
    if miss: raise ValueError(f'missing {miss} columns={raw.columns[:10]}')
    df=df[need].copy(); df['datetime']=pd.to_datetime(df.datetime,errors='coerce')
    for c in ['open','high','low','close','volume']: df[c]=pd.to_numeric(df[c],errors='coerce')
    df=df.dropna(subset=['datetime','open','high','low','close']).drop_duplicates('datetime').sort_values('datetime')
    df=df[df.datetime>=WARM]
    t=df.datetime.dt.time; df=df[(t>=pd.Timestamp('09:30').time())&(t<pd.Timestamp('16:00').time())]
    df['date']=df.datetime.dt.normalize()
    return df.set_index('datetime')[['open','high','low','close','volume','date']].astype({'open':'float64','high':'float64','low':'float64','close':'float64','volume':'float64'})

def resample(df,rule): return df.resample(rule,label='right',closed='right').agg({'open':'first','high':'max','low':'min','close':'last','volume':'sum'}).dropna()
def daily(df):
    g=df.groupby('date',sort=True); out=pd.DataFrame({'open':g.open.first(),'high':g.high.max(),'low':g.low.min(),'close':g.close.last(),'volume':g.volume.sum()}); out.index=pd.to_datetime(out.index); return out

def heikin(df):
    o,h,l,c=[df[x].to_numpy(float) for x in ['open','high','low','close']]
    hc=(o+h+l+c)/4; ho=np.full(len(hc),np.nan)
    if len(hc):
        ho[0]=(o[0]+c[0])/2
        for i in range(1,len(hc)): ho[i]=(ho[i-1]+hc[i-1])/2
    return pd.DataFrame({'open':ho,'high':np.maximum.reduce([h,ho,hc]),'low':np.minimum.reduce([l,ho,hc]),'close':hc,'volume':df.volume.to_numpy(float)},index=df.index)

def rma(s,n):
    vals=pd.Series(s,dtype=float).to_numpy(float); out=np.full(len(vals),np.nan); st=None
    for i in range(n-1,len(vals)):
        w=vals[i-n+1:i+1]
        if np.isfinite(w).all(): out[i]=w.mean(); st=i+1; break
    if st is None: return pd.Series(out,index=s.index)
    for j in range(st,len(vals)): out[j]=out[j-1] if not np.isfinite(vals[j]) else (out[j-1]*(n-1)+vals[j])/n
    return pd.Series(out,index=s.index)

def dmi(df):
    h,l,c=df.high,df.low,df.close; up=h.diff(); dn=-l.diff(); pdm=((up>dn)&(up>0))*up; mdm=((dn>up)&(dn>0))*dn; pc=c.shift(1); tr=pd.concat([(h-l).abs(),(h-pc).abs(),(l-pc).abs()],axis=1).max(axis=1)
    trur=rma(tr,DMI_LEN); pr=rma(pdm.fillna(0),DMI_LEN); mr=rma(mdm.fillna(0),DMI_LEN); pdi=100*pr/trur; mdi=100*mr/trur; dx=100*(pdi-mdi).abs()/(pdi+mdi).replace(0,np.nan); adx=rma(dx.fillna(0),ADX_LEN)
    out=df.copy(); out['pDI']=pdi; out['mDI']=mdi; out['adx']=adx; out['plusDM_rma']=pr; out['minusDM_rma']=mr; out['trur_rma']=trur
    out['blue']=adx>adx.shift(1); out['blue_ignition']=(adx>adx.shift(1))&(adx.shift(1)<=adx.shift(2)); out['orange_ignition']=(adx<=adx.shift(1))&(adx.shift(1)>adx.shift(2)); out['bull_blue']=out.blue&(pdi>mdi); out['bull_blue_ignition']=out.blue_ignition&(pdi>mdi); out['bull_orange_ignition']=out.orange_ignition&(pdi>mdi)
    return out

def gate(st):
    out=[]; go=ff=sb=had=False; pp=pm=pa=pa2=np.nan
    for r in st.itertuples():
        p,m,a=r.pDI,r.mDI,r.adx
        if not all(np.isfinite(x) for x in [p,m,a,pp,pm,pa,pa2]): out.append(False); pa2=pa; pa=a; pp=p; pm=m; continue
        if not p>m: go=ff=sb=had=False
        else:
            t1=(p>m and pp<=pm and p>DI_THRESH and pp<=DI_THRESH and not ff); blue=(a>pa and pa<=pa2); orange=(a<=pa and pa>pa2)
            if go:
                if a>pa: had=True
                if orange and had: go=ff=had=False
            if t1: go=True; ff=True; sb=True; had=False
            elif blue and p>m:
                if sb: sb=False
                elif not ff: go=True; ff=True; had=True
        out.append(go); pa2=pa; pa=a; pp=p; pm=m
    ret=st.copy(); ret['tbc_gate']=out; return ret

def wt(df,n1=10,n2=21):
    ap=(df.high+df.low+df.close)/3; esa=ap.ewm(span=n1,adjust=False,min_periods=n1).mean(); d=(ap-esa).abs().ewm(span=n1,adjust=False,min_periods=n1).mean(); ci=(ap-esa)/(0.015*d.replace(0,np.nan)); wt1=ci.ewm(span=n2,adjust=False,min_periods=n2).mean(); wt2=wt1.rolling(4,min_periods=1).mean(); return wt1,wt2

def rsi(s,n=14):
    d=s.diff(); up=d.clip(lower=0); dn=(-d).clip(lower=0); rs=up.ewm(alpha=1/n,adjust=False,min_periods=n).mean()/dn.ewm(alpha=1/n,adjust=False,min_periods=n).mean().replace(0,np.nan); return 100-100/(1+rs)
def cci(df,n=20):
    tp=(df.high+df.low+df.close)/3; ma=tp.rolling(n,min_periods=n).mean(); md=(tp-ma).abs().rolling(n,min_periods=n).mean(); return (tp-ma)/(0.015*md.replace(0,np.nan))
def enrich_tf(df):
    out=dmi(df); out['wt1'],out['wt2']=wt(df); out['wt_diff']=out.wt1-out.wt2; out['rsi14']=rsi(df.close); out['cci20']=cci(df); out['occ']=df.close.ewm(span=8,adjust=False,min_periods=8).mean()-df.open.ewm(span=8,adjust=False,min_periods=8).mean(); return out

def shadow_day(day,st,date,use_ha=True):
    if day is None or date not in st.index: return pd.DataFrame()
    i=st.index.get_loc(date)
    if i<2: return pd.DataFrame()
    prev=st.iloc[i-1]; prev2=st.iloc[i-2]
    if not (np.isfinite(prev.adx) and np.isfinite(prev2.adx) and np.isfinite(prev.trur_rma)): return pd.DataFrame()
    n=len(day)
    if n<SAMPLE_MIN: return pd.DataFrame()
    idx=np.arange(SAMPLE_MIN-1,n,SAMPLE_MIN); sub=day.iloc[idx]
    rh=day.high.cummax().iloc[idx].to_numpy(float); rl=day.low.cummin().iloc[idx].to_numpy(float); rc=sub.close.to_numpy(float); cv=day.volume.cumsum().iloc[idx].to_numpy(float); ro=float(day.open.iloc[0])
    if use_ha:
        ho=(float(prev.open)+float(prev.close))/2; cc=(ro+rh+rl+rc)/4; h=np.maximum.reduce([rh,np.full_like(rh,ho),cc]); l=np.minimum.reduce([rl,np.full_like(rl,ho),cc])
    else: h,l=rh,rl
    up=h-float(prev.high); dn=float(prev.low)-l; pdm=np.where((up>dn)&(up>0),up,0); mdm=np.where((dn>up)&(dn>0),dn,0); tr=np.maximum.reduce([h-l,np.abs(h-float(prev.close)),np.abs(l-float(prev.close))])
    trur=(float(prev.trur_rma)*(DMI_LEN-1)+tr)/DMI_LEN; pr=(float(prev.plusDM_rma)*(DMI_LEN-1)+pdm)/DMI_LEN; mr=(float(prev.minusDM_rma)*(DMI_LEN-1)+mdm)/DMI_LEN; pdi=100*pr/np.where(trur==0,np.nan,trur); mdi=100*mr/np.where(trur==0,np.nan,trur); dx=100*np.abs(pdi-mdi)/np.where(pdi+mdi==0,np.nan,pdi+mdi); adx=(float(prev.adx)*(ADX_LEN-1)+dx)/ADX_LEN
    res=pd.DataFrame({'datetime':sub.index,'pDI_shadow':pdi,'mDI_shadow':mdi,'adx_shadow':adx,'real_close':rc,'real_high_sofar':rh,'real_low_sofar':rl,'cum_volume':cv})
    res['blue_ign']=(res.adx_shadow>float(prev.adx))&(float(prev.adx)<=float(prev2.adx))&(res.pDI_shadow>res.mDI_shadow)
    res['bull_blue']=(res.adx_shadow>float(prev.adx))&(res.pDI_shadow>res.mDI_shadow)
    res['orange_any']=(res.adx_shadow<=float(prev.adx))&(float(prev.adx)>float(prev2.adx))
    res['orange_bull']=res.orange_any&(res.pDI_shadow>res.mDI_shadow)
    res['orange_after_prev_bull']=res.orange_any&bool(prev.pDI>prev.mDI and prev.adx>prev2.adx)
    res['shadow_adx_slope']=res.adx_shadow-float(prev.adx); res['shadow_di_spread']=res.pDI_shadow-res.mDI_shadow
    return res

def next_open_idx(index,ts):
    i=index.searchsorted(pd.Timestamp(ts),side='right'); return None if i>=len(index) else int(i)
def max_high_between(df,start_ts,end_ts):
    lo=df.index.searchsorted(pd.Timestamp(start_ts),side='left'); hi=df.index.searchsorted(pd.Timestamp(end_ts),side='right')
    if hi<=lo: return np.nan,pd.NaT
    s=df.high.iloc[lo:hi]
    if s.empty: return np.nan,pd.NaT
    j=s.idxmax(); return float(s.loc[j]),pd.Timestamp(j)

def process_file(path):
    sym=Path(path).stem
    raw=pd.read_parquet(path); df=standardize_raw(raw)
    if len(df)<1000: return pd.DataFrame()
    idx=df.index; d=daily(df)
    if len(d)<80: return pd.DataFrame()
    pc=d.close.shift(1); tr=pd.concat([(d.high-d.low).abs(),(d.high-pc).abs(),(d.low-pc).abs()],axis=1).max(axis=1)
    d['ATR14_prev']=tr.rolling(14,min_periods=5).mean().shift(1); d['avg_range20_prev']=(d.high-d.low).rolling(20,min_periods=5).mean().shift(1); d['prev_high10']=d.high.rolling(10,min_periods=2).max().shift(1); d['prev_high20']=d.high.rolling(20,min_periods=5).max().shift(1); d['avg_vol20_prev']=d.volume.rolling(20,min_periods=5).mean().shift(1); d['prior_range_pct']=((d.high-d.low)/d.close).shift(1); d['gap_pct']=d.open/d.close.shift(1)
    ha=dmi(heikin(d)); norm=dmi(d); weekly=gate(dmi(heikin(resample(d,'W-FRI')))); monthly=gate(dmi(heikin(resample(d,'ME')))); h2=enrich_tf(resample(df,'2h')); h2ha=enrich_tf(heikin(resample(df,'2h')))
    groups={pd.Timestamp(k):v for k,v in df.groupby('date',sort=True)}; date_list=list(d.index); date_arr=np.array(date_list,dtype='datetime64[ns]'); opens={pd.Timestamp(k):(v.index[0],float(v.open.iloc[0])) for k,v in groups.items() if len(v)}
    sha_cache={}; sn_cache={}
    for date in date_list:
        if date in groups:
            sha_cache[date]=shadow_day(groups[date],ha,date,True)
            sn_cache[date]=shadow_day(groups[date],norm,date,False)
    rows=[]
    for date in [x for x in date_list if x>=START]:
        pw=weekly.index.searchsorted(date,side='left')-1; pm=monthly.index.searchsorted(date,side='left')-1
        if not ((pw>=0 and bool(weekly.tbc_gate.iloc[pw])) or (pm>=0 and bool(monthly.tbc_gate.iloc[pm]))): continue
        sha=sha_cache.get(date,pd.DataFrame())
        if sha.empty: continue
        cc=sha[sha.blue_ign]
        if cc.empty: continue
        er=cc.iloc[0]; det=pd.Timestamp(er.datetime); ei=next_open_idx(idx,det)
        if ei is None: continue
        entry_ts=idx[ei]; entry=float(df.open.iloc[ei])
        # confirmed normal orange next-open fallback; exit next trading day after completed orange bar
        pos=norm.index.searchsorted(date,side='right'); win=norm.iloc[pos:pos+MAX_SCAN_DAYS]
        oo=win[win.orange_ignition.fillna(False)]
        if oo.empty: continue
        orange_date=pd.Timestamp(oo.index[0]); nd_pos=np.searchsorted(date_arr,np.datetime64(orange_date),side='right')
        if nd_pos>=len(date_list): continue
        fallback_day=pd.Timestamp(date_list[nd_pos]); fallback_ts,fallback_px=opens.get(fallback_day,(None,np.nan))
        if fallback_ts is None or fallback_ts<=entry_ts: continue
        def scan(col):
            sp=np.searchsorted(date_arr,np.datetime64(date),side='left'); ep=min(len(date_list),sp+MAX_SCAN_DAYS)
            for dd in date_list[sp:ep]:
                sn=sn_cache.get(pd.Timestamp(dd),pd.DataFrame())
                if sn.empty: continue
                if pd.Timestamp(dd)==pd.Timestamp(date): sn=sn[sn.datetime>=entry_ts]
                if sn.empty: continue
                c=sn[sn[col]]
                if len(c): return pd.Timestamp(c.iloc[0].datetime)
            return pd.NaT
        exit_detect={
            'shadow_orange_any_5m':scan('orange_any'),
            'shadow_bull_orange_5m':scan('orange_bull'),
            'shadow_orange_after_prev_bull_5m':scan('orange_after_prev_bull'),
            'confirmed_orange_next_open':fallback_ts,
        }
        low_sf=float(er.real_low_sofar); high_sf=float(er.real_high_sofar); close_sf=float(er.real_close); rng=max(high_sf-low_sf,1e-12)
        avg=d.loc[date,'avg_range20_prev']; rr=rng/avg if np.isfinite(avg) and avg>0 else 0
        cl=(close_sf-low_sf)/rng; prevh10=d.loc[date,'prev_high10']; prevh20=d.loc[date,'prev_high20']; avgvol=d.loc[date,'avg_vol20_prev']; mins=(det.hour*60+det.minute)-(9*60+30); tf=max(1,mins+1)/390; volratio=(float(er.cum_volume)/avgvol/tf) if np.isfinite(avgvol) and avgvol>0 else 0
        risk_lsf1=max((entry-low_sf)/entry,.01); risk_lsf2=max((entry-low_sf)/entry,.02); atr=d.loc[date,'ATR14_prev']; atrpct=atr/entry if np.isfinite(atr) and atr>0 else 0
        risks={
            'ATR0.3':0.3*atrpct if atrpct>0 else risk_lsf1,
            'ATR0.5':0.5*atrpct if atrpct>0 else risk_lsf1,
            'ATR0.6':0.6*atrpct if atrpct>0 else risk_lsf1,
            'ATR0.9':0.9*atrpct if atrpct>0 else risk_lsf1,
            'LSF1':risk_lsf1,
            'LSF2':risk_lsf2,
        }
        sn=sn_cache.get(date,pd.DataFrame()); normal_align=False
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
        common={'symbol':sym,'entry_day':date,'det_ts':det,'entry_ts':entry_ts,'entry_price':entry,'orange_date':orange_date,'fallback_exit_ts':fallback_ts,'fallback_exit_price':fallback_px,'offered_mfe_pct':offered,'offered_peak_ts':offered_ts,'risk_lsf1':risk_lsf1,'risk_lsf2':risk_lsf2,'range_ratio_sofar':rr,'close_loc':cl,'vol_pace_ratio':volratio,'shadow_adx_slope':float(er.shadow_adx_slope),'shadow_di_spread':float(er.shadow_di_spread),'shadow_adx':float(er.adx_shadow),'shadow_pdi':float(er.pDI_shadow),'shadow_mdi':float(er.mDI_shadow),'fuel_count':fuel,'core_fuel_count':core,'structure_count':struct,'close_loc_x_range':cl*feats['range_exp_1p2'],'close_loc_x_fuel':cl*fuel,'gap_pct':float(d.loc[date,'gap_pct']) if np.isfinite(d.loc[date,'gap_pct']) else 0,'time_frac':tf,'prior_atr_pct':atrpct,'prior_range_pct':float(d.loc[date,'prior_range_pct']) if np.isfinite(d.loc[date,'prior_range_pct']) else 0,**feats,**h2f}
        # variant map
        variant_map={
            'Base aggressive ATR0.3':('Base','ATR0.3',True),
            'Base aggressive ATR0.5':('Base','ATR0.5',True),
            'Base practical low-so-far 1%':('Base','LSF1',True),
            'Base conservative ATR0.9':('Base','ATR0.9',True),
            'Base smoother low-so-far 2%':('Base','LSF2',True),
            'Balanced FE ATR0.5':('Balanced FE','ATR0.5', bool(align2h_ha_norm and (feats['range_exp_1p2'] or feats['break10'] or feats['normal_align']))),
            'Balanced FE low-so-far 1%':('Balanced FE','LSF1', bool(align2h_ha_norm and (feats['range_exp_1p2'] or feats['break10'] or feats['normal_align']))),
            'Press aggressive ATR0.3':('Press','ATR0.3', bool(feats['range_exp_1p2'] and feats['close_top30'] and align2h_ha_norm)),
            'Press ATR0.5':('Press','ATR0.5', bool(feats['range_exp_1p2'] and feats['close_top30'] and align2h_ha_norm)),
            'Press smoother ATR0.6':('Press','ATR0.6', bool(feats['range_exp_1p2'] and feats['close_top30'] and align2h_ha_norm)),
            'Press clean low-so-far 1%':('Press','LSF1', bool(feats['range_exp_1p2'] and feats['close_top30'] and align2h_ha_norm)),
            'Press smoother low-so-far 2%':('Press','LSF2', bool(feats['range_exp_1p2'] and feats['close_top30'] and align2h_ha_norm)),
        }
        for rule,ts in exit_detect.items():
            if pd.isna(ts) or ts<=entry_ts or ts>fallback_ts:
                ts=fallback_ts; px=fallback_px; actual_ts=fallback_ts
            elif rule.startswith('shadow'):
                xi=next_open_idx(idx,ts)
                if xi is None: continue
                actual_ts=idx[xi]; px=float(df.open.iloc[xi])
            else:
                actual_ts=fallback_ts; px=fallback_px
            ret=px/entry-1
            for strat,(sleeve,rn,ok) in variant_map.items():
                if not ok: continue
                risk=risks.get(rn,np.nan)
                if not (np.isfinite(risk) and risk>0): continue
                rows.append({**common,'strategy':strat,'sleeve':sleeve,'exit_rule':rule,'risk_model':rn,'risk_pct':risk,'exit_ts':actual_ts,'exit_price':px,'ret_pct':ret,'R':ret/risk,'capture_ratio':ret/offered if offered>0 else np.nan,'giveback_pct':offered-ret if offered>0 else np.nan,'used_fallback_for_shadow':bool(actual_ts==fallback_ts and rule.startswith('shadow'))})
    return pd.DataFrame(rows)

def perf(df,rcol='R'):
    r=pd.to_numeric(df[rcol],errors='coerce').replace([np.inf,-np.inf],np.nan).dropna().values
    if len(r)==0: return {'N':0}
    w=r[r>0]; l=r[r<0]; cum=np.cumsum(r); peak=np.maximum.accumulate(np.r_[0,cum])[:-1]; dd=float(np.max(peak-cum)) if len(cum) else 0.0; down=np.minimum(r,0); ddv=np.sqrt(np.mean(down*down))
    out={'N':len(r),'SumR':float(r.sum()),'AvgR':float(r.mean()),'MedianR':float(np.median(r)),'WR':float((r>0).mean()),'PF':float(w.sum()/abs(l.sum())) if len(l) and abs(l.sum())>1e-12 else np.inf,'MaxDD_R':dd,'SQN_down':float(r.mean()/ddv*np.sqrt(len(r))) if ddv>1e-12 else np.inf,'BestR':float(r.max()),'WorstR':float(r.min()),'MedianRetPct':float(df.ret_pct.median()) if 'ret_pct' in df else np.nan,'MedianOfferedMFE':float(df.offered_mfe_pct.median()) if 'offered_mfe_pct' in df else np.nan,'MedianCapture':float(df.capture_ratio.median()) if 'capture_ratio' in df else np.nan,'MeanCapture':float(df.capture_ratio.mean()) if 'capture_ratio' in df else np.nan,'MedianGiveback':float(df.giveback_pct.median()) if 'giveback_pct' in df else np.nan}
    for th in [.05,.10,.20]:
        if 'offered_mfe_pct' in df:
            g=df[df.offered_mfe_pct>=th]
            if len(g):
                out[f'N_FE{int(th*100)}']=len(g); out[f'MedianCapture_FE{int(th*100)}']=float(g.capture_ratio.median()); out[f'WeightedCapture_FE{int(th*100)}']=float(g.ret_pct.sum()/g.offered_mfe_pct.sum()) if abs(g.offered_mfe_pct.sum())>1e-12 else np.nan
    return out

def summarize(df,cols,rcol='R'):
    rows=[]
    for keys,g in df.groupby(cols,dropna=False):
        if not isinstance(keys,tuple): keys=(keys,)
        rows.append({**dict(zip(cols,keys)),**perf(g,rcol)})
    return pd.DataFrame(rows)

def train_and_score(trades):
    # one event per symbol/entry for training, regardless variant; use LSF1 + shadow_any for labels/features
    base=trades[(trades.strategy=='Base practical low-so-far 1%')&(trades.exit_rule=='shadow_orange_any_5m')].sort_values(['symbol','entry_ts']).drop_duplicates(['symbol','entry_ts']).copy()
    base['tiny_label']=(base.offered_mfe_pct<.02).astype(int); base['real_label']=(base.offered_mfe_pct>=.05).astype(int); base['monster_label']=(base.offered_mfe_pct>=.10).astype(int)
    for f in FEATURES:
        if f not in base: base[f]=0
        base[f]=pd.to_numeric(base[f],errors='coerce').replace([np.inf,-np.inf],np.nan).fillna(0)
    syms=np.array(sorted(base.symbol.unique())); np.random.RandomState(SEED).shuffle(syms); hold=set(syms[:max(1,int(round(HOLDOUT_FRAC*len(syms))))]);
    tr=base[~base.symbol.isin(hold)].copy(); ho=base[base.symbol.isin(hold)].copy()
    models={}; metrics=[]
    for lab,pcol in [('tiny_label','p_tiny'),('real_label','p_real'),('monster_label','p_monster')]:
        if len(tr)<10 or len(np.unique(tr[lab]))<2:
            val=float(tr[lab].mean()) if len(tr) else 0.0; base[pcol]=val; auc=ap=br=np.nan
        else:
            clf=RandomForestClassifier(n_estimators=400,max_depth=6,min_samples_leaf=8,random_state=SEED,n_jobs=-1,class_weight='balanced_subsample')
            clf.fit(tr[FEATURES],tr[lab]); models[lab]=clf; base[pcol]=clf.predict_proba(base[FEATURES])[:,1]
            pred=base.loc[base.symbol.isin(hold),pcol].values; y=base.loc[base.symbol.isin(hold),lab].values
            auc=roc_auc_score(y,pred) if len(np.unique(y))>1 else np.nan; ap=average_precision_score(y,pred) if len(np.unique(y))>1 else np.nan; br=brier_score_loss(y,pred) if len(np.unique(y))>1 else np.nan
        metrics.append({'target':lab,'train_N':len(tr),'holdout_N':len(ho),'train_symbols':len(set(tr.symbol)),'holdout_symbols':len(hold),'train_pos_rate':float(tr[lab].mean()) if len(tr) else np.nan,'holdout_pos_rate':float(ho[lab].mean()) if len(ho) else np.nan,'holdout_AUC':auc,'holdout_AP':ap,'holdout_Brier':br})
    # train thresholds from train preds only
    trp=base[~base.symbol.isin(hold)]
    thr={'MONSTER_CUT':trp.p_monster.quantile(.90) if len(trp) else 1,'REAL_CUT':trp.p_real.quantile(.75) if len(trp) else 1,'TINY_HIGH':trp.p_tiny.quantile(.70) if len(trp) else 1,'TINY_MED':trp.p_tiny.quantile(.50) if len(trp) else 0,'REAL_LOW':trp.p_real.quantile(.25) if len(trp) else 0}
    probs=base[['symbol','entry_ts','p_tiny','p_real','p_monster']].drop_duplicates(['symbol','entry_ts'])
    scored=trades.merge(probs,on=['symbol','entry_ts'],how='left')
    for c in ['p_tiny','p_real','p_monster']: scored[c]=scored[c].fillna(0.0)
    def assign(df,mode,sizes):
        df=df.copy(); b=np.full(len(df),'Normal/base',object); mult=np.full(len(df),sizes['Normal/base'],dtype=float)
        pt=df.p_tiny.values; pr=df.p_real.values; pm=df.p_monster.values
        im=(pm>=thr['MONSTER_CUT'])&(pt<=thr['TINY_MED']); ir=(~im)&(pr>=thr['REAL_CUT'])&(pt<=thr['TINY_MED']); it=(~im)&(~ir)&((pt>=thr['TINY_HIGH'])|(pr<=thr['REAL_LOW']))
        b[im]='Monster FE high'; mult[im]=sizes['Monster FE high']; b[ir]='Real FE high'; mult[ir]=sizes['Real FE high']; b[it]='Tiny risk high'; mult[it]=sizes['Tiny risk high']
        df['ml_bucket']=b; df['size_mode']=mode; df['size_mult']=mult; df['sized_R']=df.R*mult; df['sized_ret_pct']=df.ret_pct*mult; return df
    scored_all=pd.concat([assign(scored,mode,sizes) for mode,sizes in SIZE_PRESETS.items()],ignore_index=True)
    scored_all['is_holdout_symbol']=scored_all.symbol.isin(hold)

    # ---------------- SAVE VALIDATION MODEL ----------------
    meta_val={
        'model_type':'VALIDATION_symbol_holdout',
        'trained_on_all_symbols':False,
        'feature_columns':FEATURES,
        'abs_cutoffs':thr,
        'size_presets':SIZE_PRESETS,
        'n_symbols':int(base.symbol.nunique()),
        'n_candidates':int(len(base)),
        'holdout_symbols':sorted(list(map(str, hold))),
        'notes':'No-lookahead entry ML. Features are detection-time only. Thresholds from train-symbol predictions only.'
    }
    for label,model in models.items():
        joblib.dump(model, MODEL_VAL_DIR / f'frozen_{label}.joblib')
    joblib.dump(meta_val, MODEL_VAL_DIR / 'frozen_meta.joblib')
    (MODEL_VAL_DIR/'frozen_model_contract.json').write_text(json.dumps(meta_val,indent=2,default=str),encoding='utf-8')

    # ---------------- TRAIN + SAVE FINAL DEPLOYMENT MODEL ON ALL SYMBOLS ----------------
    final_models={}
    final_scored=base.copy()
    for lab,pcol in [('tiny_label','p_tiny'),('real_label','p_real'),('monster_label','p_monster')]:
        clf=RandomForestClassifier(n_estimators=400,max_depth=6,min_samples_leaf=8,random_state=SEED,n_jobs=-1,class_weight='balanced_subsample')
        clf.fit(base[FEATURES],base[lab])
        final_models[lab]=clf
        final_scored[pcol]=clf.predict_proba(base[FEATURES])[:,1]
    final_thr={'MONSTER_CUT':final_scored.p_monster.quantile(.90),'REAL_CUT':final_scored.p_real.quantile(.75),'TINY_HIGH':final_scored.p_tiny.quantile(.70),'TINY_MED':final_scored.p_tiny.quantile(.50),'REAL_LOW':final_scored.p_real.quantile(.25)}
    final_thr={k:float(v) for k,v in final_thr.items()}
    meta_final={
        'model_type':'FINAL_deployment_all_symbols',
        'trained_on_all_symbols':True,
        'feature_columns':FEATURES,
        'abs_cutoffs':final_thr,
        'size_presets':SIZE_PRESETS,
        'n_symbols':int(base.symbol.nunique()),
        'n_candidates':int(len(base)),
        'notes':'Use this MODEL_DIR in the clean strategy runner. No training happens in deployment.'
    }
    for label,model in final_models.items():
        joblib.dump(model, MODEL_FINAL_DIR / f'frozen_{label}.joblib')
    joblib.dump(meta_final, MODEL_FINAL_DIR / 'frozen_meta.joblib')
    (MODEL_FINAL_DIR/'frozen_model_contract.json').write_text(json.dumps(meta_final,indent=2,default=str),encoding='utf-8')
    final_scored.to_csv(OUT/'ENTRY_ML_base_events_FINAL_scored.csv',index=False)
    pd.DataFrame([final_thr]).to_csv(OUT/'ENTRY_ML_final_thresholds.csv',index=False)

    return scored_all, pd.DataFrame(metrics), pd.DataFrame([thr]), list(hold), base

def main():
    extract_zip()
    pattern = '**/' + PARQUET_GLOB if RECURSIVE_PARQUET_SEARCH else PARQUET_GLOB
    all_files = sorted([p for p in BASE.glob(pattern) if p.is_file()])
    files = all_files[TICKER_START:] if TICKER_LIMIT is None else all_files[TICKER_START:TICKER_START+int(TICKER_LIMIT)]
    log('='*100); log('PREFORK SHADOW-ORANGE ENTRY-ML LARGE-UNIVERSE TRAINER — NO LOOKAHEAD'); log('='*100)
    log(f'parquet_dir : {BASE}')
    log(f'output_dir  : {OUT}')
    log(f'cache_dir   : {CACHE_DIR}')
    log(f'all files   : {len(all_files):,}')
    log(f'run slice   : start={TICKER_START}, limit={TICKER_LIMIT}, run={len(files):,}')
    t=time.time(); parts=[]; errs=[]
    for i,p in enumerate(files,1):
        try:
            cache_path = CACHE_DIR / f'{p.stem}__trades.csv'
            if USE_CACHE and cache_path.exists() and not REPROCESS_EXISTING_CACHE:
                df = pd.read_csv(cache_path); status='cache'
            else:
                df = process_file(p); df.to_csv(cache_path,index=False); status='new'
            parts.append(df)
            if i==1 or i%25==0 or i==len(files):
                log(f'[{i:05d}/{len(files)}] {p.stem:<14} {status:<5} rows={len(df):>7,} cum={sum(len(x) for x in parts):>9,} elapsed={(time.time()-t)/60:.1f}m')
        except Exception as e:
            errs.append({'symbol':p.stem,'error':repr(e)}); log(f'ERR {p.stem}: {e}')
    trades=pd.concat([x for x in parts if len(x)],ignore_index=True) if any(len(x) for x in parts) else pd.DataFrame()
    trades.to_csv(OUT/'ALL_clean_prefork_shadow_orange_trades.csv',index=False); pd.DataFrame(errs).to_csv(OUT/'ERRORS.csv',index=False)
    log(f'raw trades rows={len(trades):,}, symbols={trades.symbol.nunique() if len(trades) else 0}')
    if trades.empty: return
    flat_summary=summarize(trades,['strategy','exit_rule'],'R').sort_values(['exit_rule','AvgR'],ascending=[True,False])
    flat_summary.to_csv(OUT/'SUMMARY_all_variants_flat.csv',index=False)
    scored,ml_metrics,thr,hold,baseevents=train_and_score(trades)
    scored.to_csv(OUT/'ALL_scored_sizing_modes.csv',index=False); ml_metrics.to_csv(OUT/'ENTRY_ML_metrics.csv',index=False); thr.to_csv(OUT/'ENTRY_ML_thresholds.csv',index=False); baseevents.to_csv(OUT/'ENTRY_ML_base_events.csv',index=False)
    sized_summary_holdout=summarize(scored[scored.is_holdout_symbol],['size_mode','strategy','exit_rule'],'sized_R').sort_values(['size_mode','exit_rule','AvgR'],ascending=[True,True,False])
    sized_summary_all=summarize(scored,['size_mode','strategy','exit_rule'],'sized_R').sort_values(['size_mode','exit_rule','AvgR'],ascending=[True,True,False])
    sized_summary_holdout.to_csv(OUT/'SUMMARY_all_variants_sized_HOLDOUT_SYMBOLS.csv',index=False)
    sized_summary_all.to_csv(OUT/'SUMMARY_all_variants_sized_ALL_SYMBOLS.csv',index=False)
    # focus exit variants for output
    order=['Base aggressive ATR0.3','Base aggressive ATR0.5','Base practical low-so-far 1%','Base conservative ATR0.9','Base smoother low-so-far 2%','Balanced FE ATR0.5','Balanced FE low-so-far 1%','Press aggressive ATR0.3','Press ATR0.5','Press smoother ATR0.6','Press clean low-so-far 1%','Press smoother low-so-far 2%']
    focus_exits=['shadow_orange_after_prev_bull_5m','shadow_orange_any_5m','confirmed_orange_next_open']
    for exit_rule in focus_exits:
        sub=sized_summary_holdout[(sized_summary_holdout.exit_rule==exit_rule)&(sized_summary_holdout.size_mode.isin(['FLAT','CURRENT','S','RA']))].copy()
        sub['strategy']=pd.Categorical(sub.strategy, categories=order, ordered=True)
        sub=sub.sort_values(['size_mode','strategy'])
        sub.to_csv(OUT/f'FOCUS_HOLDOUT_{exit_rule}.csv',index=False)
    # zip outputs
    zp=OUT.parent / f'{RUN_NAME}_outputs.zip'
    with zipfile.ZipFile(zp,'w',zipfile.ZIP_DEFLATED) as z:
        for f in OUT.rglob('*'):
            z.write(f,arcname=f'{RUN_NAME}/{f.name}')
    log('='*100); log('ML metrics:'); log(ml_metrics.to_string(index=False)); log('Top holdout CURRENT shadow_orange_after_prev_bull:')
    top=sized_summary_holdout[(sized_summary_holdout.size_mode=='CURRENT')&(sized_summary_holdout.exit_rule=='shadow_orange_after_prev_bull_5m')].copy().sort_values('AvgR',ascending=False)
    log(top[['strategy','N','SumR','AvgR','MedianR','WR','PF','MaxDD_R','SQN_down']].head(20).to_string(index=False))
    log(f'Outputs: {OUT}'); log(f'Zip: {zp}'); log(f'Elapsed: {(time.time()-t)/60:.1f}m'); log('='*100)

if __name__=='__main__': main()
