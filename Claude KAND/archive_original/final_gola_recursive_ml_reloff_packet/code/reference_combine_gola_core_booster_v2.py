import pandas as pd, numpy as np, zipfile
from pathlib import Path
OUT=Path('/mnt/data/gola_core_booster_objective_v2_outputs'); OUT.mkdir(exist_ok=True)
parts=Path('/mnt/data/gola_true_weekly_shadow_core_fast_v5_parts')
daily_path=Path('/mnt/data/gola_recursive_ml_core_freeze_combined_outputs/ALL_DAILY_BOOSTER_OOFML_SIZED.csv')

def safe_read(files):
    arr=[]
    for f in files:
        if f.stat().st_size<=1: continue
        try: arr.append(pd.read_csv(f))
        except Exception: pass
    return pd.concat(arr,ignore_index=True) if arr else pd.DataFrame()
def perf_r(r):
    r=pd.Series(r).replace([np.inf,-np.inf],np.nan).dropna().astype(float).values
    if len(r)==0: return dict(N=0,SumR=0,AvgR=np.nan,MedianR=np.nan,WR=np.nan,PF=np.nan,MaxDD_R=np.nan,SQN_down=np.nan,Sharpe=np.nan,Sortino=np.nan,Calmar_R=np.nan,BestR=np.nan,WorstR=np.nan)
    w=r[r>0]; l=r[r<0]; cum=np.cumsum(r); peak=np.maximum.accumulate(np.r_[0,cum])[:-1]; dd=float(np.max(peak-cum)) if len(cum) else 0.0; mean=float(np.mean(r)); std=float(np.std(r,ddof=1)) if len(r)>1 else np.nan; down=np.minimum(r,0); ddv=np.sqrt(np.mean(down*down))
    return dict(N=len(r),SumR=float(np.sum(r)),AvgR=mean,MedianR=float(np.median(r)),WR=float((r>0).mean()),PF=float(w.sum()/abs(l.sum())) if len(l) and abs(l.sum())>1e-12 else np.inf,MaxDD_R=dd,SQN_down=float(mean/ddv*np.sqrt(len(r))) if ddv>1e-12 else np.inf,Sharpe=float(mean/std*np.sqrt(len(r))) if std and std>1e-12 else np.nan,Sortino=float(mean/ddv*np.sqrt(len(r))) if ddv>1e-12 else np.inf,Calmar_R=float(np.sum(r)/dd) if dd>1e-12 else np.inf,BestR=float(np.max(r)),WorstR=float(np.min(r)))
def daily_rel(tr):
    out={}
    out['Daily_RelOff_All']=float(tr.sized_ret_pct.sum()/tr.offered_mfe_pct.sum()) if len(tr) and abs(tr.offered_mfe_pct.sum())>1e-12 else np.nan
    for th in [0.05,0.10,0.20]:
        g=tr[tr.offered_mfe_pct>=th]
        out[f'Daily_RelOff_FE{int(th*100)}']=float(g.sized_ret_pct.sum()/g.offered_mfe_pct.sum()) if len(g) and abs(g.offered_mfe_pct.sum())>1e-12 else np.nan
    return out

def phase_sums(phases, trades, datecol, retcol, prefix):
    # returns table with booster/core realized per phase by exact phase_id
    ph=phases.reset_index(drop=True).copy(); ph['phase_id']=np.arange(len(ph)); ph['phase_start']=pd.to_datetime(ph.phase_start).dt.normalize(); ph['phase_end']=pd.to_datetime(ph.phase_end).dt.normalize()
    tr=trades.copy()
    if len(tr)==0:
        ph[prefix]=0.0; return ph[['phase_id',prefix]]
    tr[datecol]=pd.to_datetime(tr[datecol]).dt.normalize()
    vals=[]
    # group by symbol to reduce work
    for sym,pgrp in ph.groupby('symbol'):
        tg=tr[tr.symbol==sym]
        if tg.empty:
            vals.extend([(pid,0.0) for pid in pgrp.phase_id]); continue
        dates=tg[datecol].values.astype('datetime64[D]'); rets=tg[retcol].values.astype(float)
        for _,p in pgrp.iterrows():
            st=np.datetime64(p.phase_start.date()); en=np.datetime64(p.phase_end.date())
            mask=(dates>=st)&(dates<=en)
            vals.append((p.phase_id,float(np.nansum(rets[mask]))))
    return pd.DataFrame(vals,columns=['phase_id',prefix])

def phase_summary(phases, realized):
    ph=phases.reset_index(drop=True).copy(); ph['phase_id']=np.arange(len(ph))
    x=ph[['phase_id','symbol','phase_start','phase_end','phase_offered_mfe_pct']].merge(realized,on='phase_id',how='left')
    x['realized']=x['realized'].fillna(0.0); x['phase_reloff']=x['realized']/x.phase_offered_mfe_pct
    return dict(Phase_N=len(x),RelOff_Sum=float(x.realized.sum()/x.phase_offered_mfe_pct.sum()) if abs(x.phase_offered_mfe_pct.sum())>1e-12 else np.nan,MedianPhaseRelOff=float(x.phase_reloff.median()),PctPhase_GE_0p8=float((x.phase_reloff>=0.8).mean()),PctPhase_GE_1p0=float((x.phase_reloff>=1.0).mean()),SumRealized=float(x.realized.sum()),SumOffered=float(x.phase_offered_mfe_pct.sum())), x

core=safe_read(sorted(parts.glob('*_core.csv'))); weekly=safe_read(sorted(parts.glob('*_weekly.csv'))); monthly=safe_read(sorted(parts.glob('*_monthly.csv')))
for df,cols in [(core,['core_entry_ts','core_entry_day']),(weekly,['phase_start','phase_end']),(monthly,['phase_start','phase_end'])]:
    for c in cols:
        if len(df) and c in df: df[c]=pd.to_datetime(df[c],errors='coerce')
for c in ['core_ret_pct','core_R','core_offered_mfe_pct','core_reloff']:
    if len(core): core[c]=pd.to_numeric(core[c],errors='coerce')

daily=pd.read_csv(daily_path)
for c in ['entry_ts','entry_day','exit_ts']:
    daily[c]=pd.to_datetime(daily[c],errors='coerce')
for c in ['sized_R','sized_ret_pct','R','ret_pct','offered_mfe_pct']:
    daily[c]=pd.to_numeric(daily[c],errors='coerce')
base=daily[(daily.strategy=='Base practical low-so-far 1%')&(daily.risk_model=='LSF1')].drop_duplicates(['symbol','entry_ts','exit_rule','size_mode','strategy','risk_model']).copy()
candidates=[('Candidate_A_REL_HOT_prevbull','REL_HOT','shadow_orange_after_prev_bull_5m'),('Candidate_B_REL_MAX_prevbull','REL_MAX','shadow_orange_after_prev_bull_5m'),('Watch_REL_MAX_bullorange','REL_MAX','shadow_bull_orange_5m')]
core_policies=sorted(core.core_policy.dropna().unique()) if len(core) else ['NO_CORE']
core_mults=[0.0,0.5,1.0,2.0,3.0,5.0]
# precompute phase sums
weekly_base=weekly.reset_index(drop=True).copy(); weekly_base['phase_id']=np.arange(len(weekly_base))
monthly_base=monthly.reset_index(drop=True).copy(); monthly_base['phase_id']=np.arange(len(monthly_base))
booster_phase={}; booster_trades={}
for cname,sm,ex in candidates:
    btr=base[(base.size_mode==sm)&(base.exit_rule==ex)].copy(); booster_trades[cname]=btr
    wb=phase_sums(weekly,btr,'entry_day','sized_ret_pct','booster') if len(weekly) else pd.DataFrame(columns=['phase_id','booster'])
    mb=phase_sums(monthly,btr,'entry_day','sized_ret_pct','booster') if len(monthly) else pd.DataFrame(columns=['phase_id','booster'])
    booster_phase[(cname,'W')]=wb; booster_phase[(cname,'M')]=mb
core_phase={}; core_trades={}
for pol in core_policies:
    ctr=core[core.core_policy==pol].copy() if len(core) and pol!='NO_CORE' else core.iloc[[]].copy(); core_trades[pol]=ctr
    cw=phase_sums(weekly,ctr,'core_entry_day','core_ret_pct','core') if len(weekly) else pd.DataFrame(columns=['phase_id','core'])
    cm=phase_sums(monthly,ctr,'core_entry_day','core_ret_pct','core') if len(monthly) else pd.DataFrame(columns=['phase_id','core'])
    core_phase[(pol,'W')]=cw; core_phase[(pol,'M')]=cm
rows=[]
for cname,sm,ex in candidates:
    btr=booster_trades[cname]; dperf=perf_r(btr.sized_R); drel=daily_rel(btr)
    for pol in core_policies:
        ctr=core_trades[pol]
        wb=booster_phase[(cname,'W')]; mb=booster_phase[(cname,'M')]; cw=core_phase[(pol,'W')]; cm=core_phase[(pol,'M')]
        for mult in core_mults:
            if pol=='NO_CORE' and mult!=0: continue
            # phase realized tables
            if len(weekly):
                wr=weekly_base[['phase_id']].merge(wb,on='phase_id',how='left').merge(cw,on='phase_id',how='left').fillna(0.0)
                wr['realized']=wr['booster']+mult*wr['core']
                ws,_=phase_summary(weekly,wr[['phase_id','realized']])
            else: ws=dict(Phase_N=0,RelOff_Sum=np.nan,MedianPhaseRelOff=np.nan,PctPhase_GE_0p8=np.nan,PctPhase_GE_1p0=np.nan,SumRealized=np.nan,SumOffered=np.nan)
            if len(monthly):
                mr=monthly_base[['phase_id']].merge(mb,on='phase_id',how='left').merge(cm,on='phase_id',how='left').fillna(0.0)
                mr['realized']=mr['booster']+mult*mr['core']
                ms,_=phase_summary(monthly,mr[['phase_id','realized']])
            else: ms=dict(Phase_N=0,RelOff_Sum=np.nan,MedianPhaseRelOff=np.nan,PctPhase_GE_0p8=np.nan,PctPhase_GE_1p0=np.nan,SumRealized=np.nan,SumOffered=np.nan)
            # combined trade R
            br=btr[['symbol','entry_ts','sized_R']].rename(columns={'entry_ts':'ts','sized_R':'R'})
            if len(ctr) and mult!=0:
                cr=ctr[['symbol','core_entry_ts','core_R']].rename(columns={'core_entry_ts':'ts','core_R':'R'}).copy(); cr['R']=cr.R*mult
                combo=pd.concat([br,cr],ignore_index=True).sort_values('ts')
            else: combo=br.sort_values('ts')
            p=perf_r(combo.R)
            objective=(1.2*np.nan_to_num(drel['Daily_RelOff_All'])+1.7*np.nan_to_num(ws['RelOff_Sum'])+1.7*np.nan_to_num(ms['RelOff_Sum'])+0.05*np.nan_to_num(p['SQN_down'])-0.0015*np.nan_to_num(p['MaxDD_R'])+0.6*np.nan_to_num(ws['PctPhase_GE_0p8'])+0.6*np.nan_to_num(ms['PctPhase_GE_0p8']))
            rows.append({'candidate':cname,'daily_size_mode':sm,'daily_exit':ex,'core_policy':pol,'core_mult':mult,'Objective':objective,**{f'Portfolio_{k}':v for k,v in p.items()},**drel,'Weekly_RelOff_Sum':ws['RelOff_Sum'],'Weekly_MedianPhaseRelOff':ws['MedianPhaseRelOff'],'Weekly_PctPhase_GE_0p8':ws['PctPhase_GE_0p8'],'Weekly_PctPhase_GE_1p0':ws['PctPhase_GE_1p0'],'Weekly_Phase_N':ws['Phase_N'],'Monthly_RelOff_Sum':ms['RelOff_Sum'],'Monthly_MedianPhaseRelOff':ms['MedianPhaseRelOff'],'Monthly_PctPhase_GE_0p8':ms['PctPhase_GE_0p8'],'Monthly_PctPhase_GE_1p0':ms['PctPhase_GE_1p0'],'Monthly_Phase_N':ms['Phase_N']})
summary=pd.DataFrame(rows).sort_values('Objective',ascending=False)
summary.to_csv(OUT/'SUMMARY_OBJECTIVE_CORE_BOOSTER_GRID.csv',index=False)
# extra summaries
pd.DataFrame([{ 'candidate':c, **perf_r(booster_trades[c].sized_R), **daily_rel(booster_trades[c])} for c,_,_ in candidates]).to_csv(OUT/'FROZEN_DAILY_CANDIDATES_ONLY.csv',index=False)
if len(core):
    cr=[]
    for pol,g in core.groupby('core_policy'):
        cr.append({'core_policy':pol,**perf_r(g.core_R),'Core_RelOff_Sum':float(g.core_ret_pct.sum()/g.core_offered_mfe_pct.sum()) if g.core_offered_mfe_pct.sum()!=0 else np.nan,'Core_MedianRelOff':float(g.core_reloff.median())})
    pd.DataFrame(cr).sort_values('Core_RelOff_Sum',ascending=False).to_csv(OUT/'SUMMARY_CORE_ONLY.csv',index=False)
# top phase details
for rank,(_,row) in enumerate(summary.head(10).iterrows(),1):
    cname=row.candidate; pol=row.core_policy; mult=float(row.core_mult)
    wb=booster_phase[(cname,'W')]; mb=booster_phase[(cname,'M')]; cw=core_phase[(pol,'W')]; cm=core_phase[(pol,'M')]
    if len(weekly):
        wr=weekly_base[['phase_id']].merge(wb,on='phase_id',how='left').merge(cw,on='phase_id',how='left').fillna(0.0); wr['realized']=wr['booster']+mult*wr['core']; _,wd=phase_summary(weekly,wr[['phase_id','realized']]); wd.to_csv(OUT/f'WEEKLY_PHASE_DETAILS_RANK{rank}.csv',index=False)
    if len(monthly):
        mr=monthly_base[['phase_id']].merge(mb,on='phase_id',how='left').merge(cm,on='phase_id',how='left').fillna(0.0); mr['realized']=mr['booster']+mult*mr['core']; _,md=phase_summary(monthly,mr[['phase_id','realized']]); md.to_csv(OUT/f'MONTHLY_PHASE_DETAILS_RANK{rank}.csv',index=False)
report=['# GOLA Core + ML Daily Booster Objective v2','',f'Daily base rows: {len(base):,}',f'Core rows: {len(core):,}',f'Weekly phases: {len(weekly):,}',f'Monthly phases: {len(monthly):,}','','Top rows:',summary.head(10).to_markdown(index=False)]
(OUT/'REPORT.md').write_text('\n'.join(report),encoding='utf-8')
z=Path('/mnt/data/gola_core_booster_objective_v2_outputs.zip')
with zipfile.ZipFile(z,'w',zipfile.ZIP_DEFLATED) as zz:
    for f in OUT.rglob('*'): zz.write(f,arcname='gola_core_booster_objective_v2_outputs/'+f.name)
print('DONE',z,'rows',len(summary),'core',len(core),'weekly',len(weekly),'monthly',len(monthly))
print(summary.head(12)[['candidate','core_policy','core_mult','Objective','Daily_RelOff_All','Weekly_RelOff_Sum','Monthly_RelOff_Sum','Portfolio_AvgR','Portfolio_SQN_down','Portfolio_MaxDD_R','Portfolio_Calmar_R','Portfolio_Sharpe','Portfolio_Sortino']].to_string(index=False))
