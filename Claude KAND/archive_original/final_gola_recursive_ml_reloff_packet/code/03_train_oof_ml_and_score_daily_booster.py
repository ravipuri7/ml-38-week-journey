from pathlib import Path
import pandas as pd, numpy as np, zipfile
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score, average_precision_score
OUT=Path('/mnt/data/gola_recursive_ml_core_freeze_combined_outputs'); OUT.mkdir(exist_ok=True)
base_old=pd.read_csv('/mnt/data/shadow_orange_entry_ml_sandbox_fast_outputs/ALL_shadow_orange_entry_ml_trades.csv', parse_dates=['entry_day','entry_ts','exit_ts','offered_peak_ts'])
new_parts=[]
for sym in ['INTC','TSLA']:
    p=Path(f'/mnt/data/{sym}_fast_daily_booster.csv')
    if p.exists(): new_parts.append(pd.read_csv(p, parse_dates=['entry_day','entry_ts','exit_ts','offered_peak_ts']))
trades=pd.concat([base_old]+new_parts,ignore_index=True)
trades['strategy']='Base practical low-so-far 1%'
trades.to_csv(OUT/'ALL_DAILY_BOOSTER_RAW_OLD_PLUS_INTC_TSLA.csv',index=False)
FEATURES=['risk_lsf1','range_ratio_sofar','close_loc','vol_pace_ratio','shadow_adx_slope','shadow_di_spread','shadow_adx','shadow_pdi','shadow_mdi','fuel_count','core_fuel_count','structure_count','close_loc_x_range','close_loc_x_fuel','range_exp_1p2','range_exp_1p5','range_exp_2p0','close_top30','close_top20','align2h_ha_norm','align2h_ha','break10','break20','normal_align','vol_pace_1p2','vol_pace_1p5','gap_pct','time_frac','prior_atr_pct','prior_range_pct','h2_di_spread','h2_adx_slope','h2_adx','h2_wt_diff','h2_rsi14','h2_occ','h2_cci20']
base=trades[(trades.exit_rule=='shadow_orange_any_5m')&(trades.risk_model=='LSF1')].sort_values(['symbol','entry_ts']).drop_duplicates(['symbol','entry_ts']).copy()
for f in FEATURES:
    if f not in base: base[f]=0
    base[f]=pd.to_numeric(base[f],errors='coerce').replace([np.inf,-np.inf],np.nan).fillna(0)
base['tiny_label']=(base.offered_mfe_pct<0.02).astype(int); base['real_label']=(base.offered_mfe_pct>=0.05).astype(int); base['monster_label']=(base.offered_mfe_pct>=0.10).astype(int)
base[['p_tiny','p_real','p_monster']]=np.nan; base['ml_bucket']='Normal/base'
n_splits=min(5, base.symbol.nunique())
metrics=[]
modelspecs={
 'tiny_label':('p_tiny', RandomForestClassifier(n_estimators=500,max_depth=6,min_samples_leaf=6,random_state=11,n_jobs=-1,class_weight='balanced_subsample')),
 'real_label':('p_real', ExtraTreesClassifier(n_estimators=500,max_depth=7,min_samples_leaf=5,random_state=22,n_jobs=-1,class_weight='balanced')),
 'monster_label':('p_monster', ExtraTreesClassifier(n_estimators=600,max_depth=7,min_samples_leaf=4,random_state=33,n_jobs=-1,class_weight='balanced'))}
folds=GroupKFold(n_splits=n_splits)
for fold,(tridx,teidx) in enumerate(folds.split(base, groups=base.symbol),1):
    trn=base.iloc[tridx].copy(); tst=base.iloc[teidx].copy(); fold_preds={}; train_preds={}
    for lab,(pcol,clf) in modelspecs.items():
        if trn[lab].nunique()<2:
            pred=np.repeat(float(trn[lab].mean()),len(tst)); trpred=np.repeat(float(trn[lab].mean()),len(trn))
        else:
            clf.fit(trn[FEATURES],trn[lab]); pred=clf.predict_proba(tst[FEATURES])[:,1]; trpred=clf.predict_proba(trn[FEATURES])[:,1]
        base.loc[base.index[teidx],pcol]=pred; fold_preds[pcol]=pred; train_preds[pcol]=trpred
        y=tst[lab].values; metrics.append({'fold':fold,'target':lab,'test_N':len(tst),'test_symbols':tst.symbol.nunique(),'pos_rate':float(y.mean()),'AUC':roc_auc_score(y,pred) if len(np.unique(y))>1 else np.nan,'AP':average_precision_score(y,pred) if len(np.unique(y))>1 else np.nan})
    trp=pd.DataFrame(train_preds)
    thr={'MONSTER_CUT':float(np.quantile(trp.p_monster,0.88)),'REAL_CUT':float(np.quantile(trp.p_real,0.70)),'TINY_HIGH':float(np.quantile(trp.p_tiny,0.70)),'TINY_MED':float(np.quantile(trp.p_tiny,0.50)),'REAL_LOW':float(np.quantile(trp.p_real,0.25))}
    pt=fold_preds['p_tiny']; pr=fold_preds['p_real']; pm=fold_preds['p_monster']
    b=np.full(len(tst),'Normal/base',object)
    im=(pm>=thr['MONSTER_CUT'])&(pt<=thr['TINY_MED']); ir=(~im)&(pr>=thr['REAL_CUT'])&(pt<=thr['TINY_MED']); it=(~im)&(~ir)&((pt>=thr['TINY_HIGH'])|(pr<=thr['REAL_LOW']))
    b[im]='Monster FE high'; b[ir]='Real FE high'; b[it]='Tiny risk high'; base.loc[base.index[teidx],'ml_bucket']=b
pd.DataFrame(metrics).to_csv(OUT/'OOF_ML_METRICS_BY_FOLD.csv',index=False)
base.to_csv(OUT/'OOF_ENTRY_EVENTS_WITH_BUCKETS.csv',index=False)
scored=trades.merge(base[['symbol','entry_ts','p_tiny','p_real','p_monster','ml_bucket']],on=['symbol','entry_ts'],how='left'); scored['ml_bucket']=scored.ml_bucket.fillna('Normal/base')
SIZE_PRESETS={
 'FLAT': {'Tiny risk high':1.0,'Normal/base':1.0,'Real FE high':1.0,'Monster FE high':1.0},
 'REL_HOT': {'Tiny risk high':0.0,'Normal/base':0.25,'Real FE high':5.0,'Monster FE high':12.0},
 'REL_MAX': {'Tiny risk high':0.0,'Normal/base':0.0,'Real FE high':6.0,'Monster FE high':15.0},
 'REL_SAFE': {'Tiny risk high':0.0,'Normal/base':0.5,'Real FE high':3.0,'Monster FE high':6.0},
 'CURRENT': {'Tiny risk high':0.25,'Normal/base':1.0,'Real FE high':3.0,'Monster FE high':5.0},
 'RA': {'Tiny risk high':0.0,'Normal/base':0.75,'Real FE high':3.5,'Monster FE high':7.0},
 'S': {'Tiny risk high':0.0,'Normal/base':1.25,'Real FE high':4.0,'Monster FE high':8.0}}
parts=[]
for mode,mapd in SIZE_PRESETS.items():
    d=scored.copy(); d['size_mode']=mode; d['size_mult']=d.ml_bucket.map(mapd).astype(float); d['sized_ret_pct']=d.ret_pct*d.size_mult; d['sized_R']=d.R*d.size_mult; d['weighted_capture']=d.sized_ret_pct/d.offered_mfe_pct.replace(0,np.nan); parts.append(d)
allrows=pd.concat(parts,ignore_index=True)
allrows.to_csv(OUT/'ALL_DAILY_BOOSTER_OOFML_SIZED.csv',index=False)
def perf(g):
    r=pd.to_numeric(g.sized_R,errors='coerce').replace([np.inf,-np.inf],np.nan).dropna().values
    if len(r)==0: return {}
    w=r[r>0]; l=r[r<0]; cum=np.cumsum(r); peak=np.maximum.accumulate(np.r_[0,cum])[:-1]; maxdd=float(np.max(peak-cum)) if len(cum) else 0.0; down=np.minimum(r,0); ddv=np.sqrt(np.mean(down*down))
    out={'N':len(r),'SumR':r.sum(),'AvgR':r.mean(),'MedianR':np.median(r),'WR':(r>0).mean(),'PF':w.sum()/abs(l.sum()) if len(l) and abs(l.sum())>1e-12 else np.inf,'MaxDD_R':maxdd,'SQN_down':r.mean()/ddv*np.sqrt(len(r)) if ddv>1e-12 else np.inf,'SumRet':g.sized_ret_pct.sum(),'SumOffered':g.offered_mfe_pct.sum(),'RelOff_sum':g.sized_ret_pct.sum()/g.offered_mfe_pct.sum() if abs(g.offered_mfe_pct.sum())>1e-12 else np.nan,'MedianRelOff':g.weighted_capture.median()}
    for th in [.05,.10,.20]:
        gg=g[g.offered_mfe_pct>=th]
        if len(gg): out[f'N_FE{int(th*100)}']=len(gg); out[f'RelOff_FE{int(th*100)}_sum']=gg.sized_ret_pct.sum()/gg.offered_mfe_pct.sum(); out[f'MedianRelOff_FE{int(th*100)}']=gg.weighted_capture.median()
    return out
summ=[]
for keys,g in allrows[allrows.risk_model=='LSF1'].groupby(['size_mode','exit_rule']): summ.append(dict(zip(['size_mode','exit_rule'],keys),**perf(g)))
sumdf=pd.DataFrame(summ).sort_values(['RelOff_FE10_sum','SQN_down'],ascending=False)
sumdf.to_csv(OUT/'SUMMARY_DAILY_BY_SIZE_EXIT.csv',index=False)
# candidate table
cand=sumdf[(sumdf.exit_rule=='shadow_orange_after_prev_bull_5m')&(sumdf.size_mode.isin(['REL_HOT','REL_MAX']))].copy()
cand.to_csv(OUT/'FROZEN_CANDIDATE_A_B_DAILY_BOOSTER.csv',index=False)
# Bucket quality
bq=[]
for b,g in base.groupby('ml_bucket'):
    bq.append({'bucket':b,'N':len(g),'tiny_rate':(g.offered_mfe_pct<.02).mean(),'real_rate':(g.offered_mfe_pct>=.05).mean(),'monster_rate':(g.offered_mfe_pct>=.10).mean(),'median_offered':g.offered_mfe_pct.median(),'mean_offered':g.offered_mfe_pct.mean()})
pd.DataFrame(bq).to_csv(OUT/'OOF_BUCKET_QUALITY.csv',index=False)
# zip
zout='/mnt/data/gola_recursive_ml_core_freeze_combined_outputs.zip'
with zipfile.ZipFile(zout,'w',zipfile.ZIP_DEFLATED) as z:
    for f in OUT.rglob('*'): z.write(f,arcname='gola_recursive_ml_core_freeze_combined_outputs/'+f.name)
print('DONE',zout)
print('symbols',base.symbol.nunique(),'events',len(base),'trades',len(trades))
print('metrics mean')
print(pd.DataFrame(metrics).groupby('target')[['AUC','AP']].mean().to_string())
print(cand.to_string(index=False))
