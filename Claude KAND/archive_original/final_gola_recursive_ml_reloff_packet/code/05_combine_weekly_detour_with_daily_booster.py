import importlib.util, pandas as pd, numpy as np, zipfile, time
from pathlib import Path
spec=importlib.util.spec_from_file_location('x','/mnt/data/run_weekly_detour_intraday_shadow_v1_normalonly.py')
x=importlib.util.module_from_spec(spec); spec.loader.exec_module(x)
OUT=Path('/mnt/data/weekly_detour_intraday_shadow_normalonly_outputs'); OUT.mkdir(exist_ok=True)
# load saved symbol parts from prior per-symbol runs
parts=Path('/mnt/data/weekly_detour_intraday_shadow_normal_parts')
def safe_read(pattern):
    arr=[]
    for f in sorted(parts.glob(pattern)):
        if f.stat().st_size<=1: continue
        try: arr.append(pd.read_csv(f))
        except Exception: pass
    return pd.concat(arr,ignore_index=True) if arr else pd.DataFrame()
core=safe_read('*_core.csv')
weekly=safe_read('*_weekly.csv')
monthly=safe_read('*_monthly.csv')
core.to_csv(OUT/'ALL_WEEKLY_DETOUR_NORMALONLY_CORE_TRADES.csv',index=False)
weekly.to_csv(OUT/'WEEKLY_PHASE_DEFS.csv',index=False)
monthly.to_csv(OUT/'MONTHLY_PHASE_DEFS.csv',index=False)
print('loaded parts',len(core),len(weekly),len(monthly),flush=True)
# load daily booster
daily=pd.read_csv(x.DAILY_EVENT_PATH)
for c in ['entry_ts','entry_day','exit_ts']:
    daily[c]=pd.to_datetime(daily[c],errors='coerce')
for c in ['sized_R','sized_ret_pct','R','ret_pct','offered_mfe_pct']:
    daily[c]=pd.to_numeric(daily[c],errors='coerce')
base=daily[(daily.strategy=='Base practical low-so-far 1%')&(daily.risk_model=='LSF1')].drop_duplicates(['symbol','entry_ts','exit_rule','size_mode','strategy','risk_model']).copy()

def perf_rets(r): return x.perf_rets(r)

def phase_sums(phases, trades, datecol, retcol):
    ph=phases.reset_index(drop=True).copy(); ph['phase_id']=np.arange(len(ph)); ph['phase_start']=pd.to_datetime(ph.phase_start).dt.normalize(); ph['phase_end']=pd.to_datetime(ph.phase_end).dt.normalize()
    if trades is None or len(trades)==0: return pd.Series(0.0,index=ph.phase_id)
    tr=trades.copy(); tr[datecol]=pd.to_datetime(tr[datecol]).dt.normalize(); tr[retcol]=pd.to_numeric(tr[retcol],errors='coerce').fillna(0.0)
    out=np.zeros(len(ph))
    for sym,pidx in ph.groupby('symbol').groups.items():
        pgrp=ph.loc[pidx]
        tg=tr[tr.symbol==sym]
        if tg.empty: continue
        dates=tg[datecol].values.astype('datetime64[D]'); rets=tg[retcol].values.astype(float)
        for idx,row in pgrp.iterrows():
            st=np.datetime64(row.phase_start.date()); en=np.datetime64(row.phase_end.date())
            out[int(row.phase_id)] = np.nansum(rets[(dates>=st)&(dates<=en)])
    return pd.Series(out,index=ph.phase_id)

def phase_metrics(ph, vals):
    if ph is None or len(ph)==0: return dict(RelOff=np.nan,Median=np.nan,PctGE08=np.nan,PctGE10=np.nan)
    x=ph.reset_index(drop=True).copy(); x['phase_id']=np.arange(len(x)); x['realized']=vals.reindex(x.phase_id).fillna(0).values; x['phase_reloff']=x.realized/x.phase_offered_mfe_pct
    return dict(RelOff=float(x.realized.sum()/x.phase_offered_mfe_pct.sum()) if abs(x.phase_offered_mfe_pct.sum())>1e-12 else np.nan,Median=float(x.phase_reloff.median()),PctGE08=float((x.phase_reloff>=0.8).mean()),PctGE10=float((x.phase_reloff>=1.0).mean()))

weekly0=weekly.reset_index(drop=True).copy(); weekly0['phase_id']=np.arange(len(weekly0))
monthly0=monthly.reset_index(drop=True).copy(); monthly0['phase_id']=np.arange(len(monthly0))
# precompute core sums by policy
core_pols=sorted(core.core_policy.unique()) if len(core) else []
core_weekly_sum={}; core_monthly_sum={}; core_perf={}
for pol in core_pols:
    cg=core[core.core_policy==pol].copy();
    core_weekly_sum[pol]=phase_sums(weekly0,cg,'core_entry_day','core_ret_pct') if len(weekly0) else pd.Series(dtype=float)
    core_monthly_sum[pol]=phase_sums(monthly0,cg,'core_entry_day','core_ret_pct') if len(monthly0) else pd.Series(dtype=float)
    core_perf[pol]=perf_rets(cg.core_R)
# core only summary
rows=[]
for pol,cg in core.groupby('core_policy'):
    pr=perf_rets(cg.core_R)
    rows.append({'core_policy':pol,'sample_min':int(cg.sample_min.iloc[0]),'grade':cg.grade.iloc[0],**pr,'Core_RelOff_sum':float(cg.core_ret_pct.sum()/cg.core_offered_mfe_pct.sum()) if abs(cg.core_offered_mfe_pct.sum())>1e-12 else np.nan,'Core_MedianRelOff':float(cg.core_reloff.median())})
pd.DataFrame(rows).sort_values(['Core_RelOff_sum','SQN_down'],ascending=False).to_csv(OUT/'SUMMARY_CORE_ONLY_BY_POLICY.csv',index=False)
# grid
candidates=[('Candidate_A_REL_HOT_prevbull','REL_HOT','shadow_orange_after_prev_bull_5m'),('Candidate_B_REL_MAX_prevbull','REL_MAX','shadow_orange_after_prev_bull_5m'),('Watch_REL_MAX_bullorange','REL_MAX','shadow_bull_orange_5m')]
core_mults=[0,1,2,3,5,8,10,12,15]
grid=[]
for cname,sm,ex in candidates:
    btr=base[(base.size_mode==sm)&(base.exit_rule==ex)].copy()
    if btr.empty: continue
    dpr=perf_rets(btr.sized_R)
    d_all=float(btr.sized_ret_pct.sum()/btr.offered_mfe_pct.sum())
    d10=btr[btr.offered_mfe_pct>=.10]; d20=btr[btr.offered_mfe_pct>=.20]
    wb=phase_sums(weekly0,btr,'entry_day','sized_ret_pct') if len(weekly0) else pd.Series(dtype=float)
    mb=phase_sums(monthly0,btr,'entry_day','sized_ret_pct') if len(monthly0) else pd.Series(dtype=float)
    for pol in ['NO_CORE']+core_pols:
        for cm in core_mults:
            if pol=='NO_CORE' and cm!=0: continue
            if pol!='NO_CORE' and cm==0: continue
            if pol=='NO_CORE':
                wr=wb.copy(); mr=mb.copy(); rstream=btr[['entry_ts','sized_R']].rename(columns={'entry_ts':'ts','sized_R':'R'})
            else:
                wr=wb.add(core_weekly_sum[pol]*cm,fill_value=0); mr=mb.add(core_monthly_sum[pol]*cm,fill_value=0)
                cg=core[core.core_policy==pol].copy(); cg['core_sized_R']=cg.core_R*cm
                rstream=pd.concat([btr[['entry_ts','sized_R']].rename(columns={'entry_ts':'ts','sized_R':'R'}), cg[['core_entry_ts','core_sized_R']].rename(columns={'core_entry_ts':'ts','core_sized_R':'R'})],ignore_index=True)
            rstream['ts']=pd.to_datetime(rstream.ts); rstream=rstream.sort_values('ts')
            pr=perf_rets(rstream.R)
            wm=phase_metrics(weekly0,wr); mm=phase_metrics(monthly0,mr)
            row={'candidate':cname,'daily_size_mode':sm,'daily_exit_rule':ex,'core_policy':pol,'core_mult':cm,
                 'Daily_RelOff_All':d_all,
                 'Daily_RelOff_FE10':float(d10.sized_ret_pct.sum()/d10.offered_mfe_pct.sum()) if len(d10) else np.nan,
                 'Daily_RelOff_FE20':float(d20.sized_ret_pct.sum()/d20.offered_mfe_pct.sum()) if len(d20) else np.nan,
                 'Weekly_RelOff':wm['RelOff'],'Weekly_MedianPhaseRelOff':wm['Median'],'Weekly_PctPhase_GE_0p8':wm['PctGE08'],
                 'Monthly_RelOff':mm['RelOff'],'Monthly_MedianPhaseRelOff':mm['Median'],'Monthly_PctPhase_GE_0p8':mm['PctGE08'],**pr}
            row['Guard_OK']=(row['Daily_RelOff_All']>=0.75) and (row['Monthly_RelOff']>=0.75) and (row['SQN_down']>=12)
            row['Objective']=2.5*row['Weekly_RelOff']+row['Monthly_RelOff']+row['Daily_RelOff_All']+min(row['SQN_down'],20)/20
            grid.append(row)
grid=pd.DataFrame(grid).sort_values(['Guard_OK','Objective','Weekly_RelOff'],ascending=[False,False,False])
grid.to_csv(OUT/'SUMMARY_WEEKLY_DETOUR_NORMALONLY_GRID.csv',index=False)
# phase detail for top guard, top weekly
for label,sub in [('best_guard',grid[grid.Guard_OK].head(1)),('best_weekly',grid.sort_values('Weekly_RelOff',ascending=False).head(1))]:
    if len(sub)==0: continue
    r=sub.iloc[0]; cname,sm,ex,pol,cm=r.candidate,r.daily_size_mode,r.daily_exit_rule,r.core_policy,r.core_mult
    btr=base[(base.size_mode==sm)&(base.exit_rule==ex)].copy(); wb=phase_sums(weekly0,btr,'entry_day','sized_ret_pct'); mb=phase_sums(monthly0,btr,'entry_day','sized_ret_pct')
    if pol!='NO_CORE':
        wr=wb.add(core_weekly_sum[pol]*cm,fill_value=0); mr=mb.add(core_monthly_sum[pol]*cm,fill_value=0)
    else: wr, mr=wb, mb
    ww=weekly0.copy(); ww['realized']=wr.reindex(ww.phase_id).fillna(0).values; ww['phase_reloff']=ww.realized/ww.phase_offered_mfe_pct
    mm=monthly0.copy(); mm['realized']=mr.reindex(mm.phase_id).fillna(0).values; mm['phase_reloff']=mm.realized/mm.phase_offered_mfe_pct
    ww.to_csv(OUT/f'WEEKLY_PHASE_DETAILS_{label}.csv',index=False); mm.to_csv(OUT/f'MONTHLY_PHASE_DETAILS_{label}.csv',index=False)
# report
rep=['# Weekly Detour Intraday Shadow Normal-Only v1','',f'Symbols: {list(x.SYMBOLS)}','', 'Clean detour: daily booster untouched; weekly campaign core entries from developing weekly shadow sampled at 5/15/30/60m; normal weekly-orange exit only.']
rep.append('\n## Top guarded rows\n')
rep.append(grid[grid.Guard_OK].head(15)[['candidate','core_policy','core_mult','Daily_RelOff_All','Weekly_RelOff','Monthly_RelOff','AvgR','PF','SQN_down','MaxDD_R','Calmar_R','Sharpe','Sortino','Objective']].to_markdown(index=False))
rep.append('\n## Top weekly rows regardless of guard\n')
rep.append(grid.sort_values('Weekly_RelOff',ascending=False).head(15)[['candidate','core_policy','core_mult','Daily_RelOff_All','Weekly_RelOff','Monthly_RelOff','AvgR','PF','SQN_down','MaxDD_R','Calmar_R','Sharpe','Sortino','Objective']].to_markdown(index=False))
(OUT/'REPORT.md').write_text('\n'.join(rep),encoding='utf-8')
zpath=Path('/mnt/data/weekly_detour_intraday_shadow_normalonly_outputs.zip')
with zipfile.ZipFile(zpath,'w',zipfile.ZIP_DEFLATED) as z:
    for f in OUT.rglob('*'):
        if f.is_file(): z.write(f,arcname='weekly_detour_intraday_shadow_normalonly_outputs/'+f.name)
print('DONE',zpath,'core',len(core),'weekly',len(weekly),'monthly',len(monthly),'grid',len(grid),flush=True)
