#!/usr/bin/env python3
# =============================================================================
# GOLA FE-QUALITY ML RUNNER
# =============================================================================
# Two clearly separated pathways (section 10 of the brief):
#
#  A. RESEARCH OOF: GroupKFold by symbol. Out-of-fold predictions only.
#     Per-fold bucket thresholds are derived from TRAIN-fold predictions only,
#     never from the held-out fold. Labels use future MFE for *label creation*
#     only; features are detection-time. -> ml_oof_predictions.csv + reports.
#
#  B. FROZEN DEPLOYMENT: train final models on all base events, persist joblib
#     artifacts + abs_cutoffs + size_presets, then run a SECOND scoring pass
#     that loads only those frozen artifacts (no training) to bucket+size every
#     trade. This is the deployment-style pathway.
#
# Bucket logic and size presets are taken verbatim from the packet (03/01).
# =============================================================================
import json
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
import joblib

# Size presets (union of those used across packet scripts 01 and 03).
SIZE_PRESETS = {
    'FLAT':    {'Tiny risk high': 1.0, 'Normal/base': 1.0,  'Real FE high': 1.0, 'Monster FE high': 1.0},
    'REL_HOT': {'Tiny risk high': 0.0, 'Normal/base': 0.25, 'Real FE high': 5.0, 'Monster FE high': 12.0},
    'REL_MAX': {'Tiny risk high': 0.0, 'Normal/base': 0.0,  'Real FE high': 6.0, 'Monster FE high': 15.0},
    'REL_SAFE':{'Tiny risk high': 0.0, 'Normal/base': 0.5,  'Real FE high': 3.0, 'Monster FE high': 6.0},
    'CURRENT': {'Tiny risk high': 0.25,'Normal/base': 1.0,  'Real FE high': 3.0, 'Monster FE high': 5.0},
    'RA':      {'Tiny risk high': 0.0, 'Normal/base': 0.75, 'Real FE high': 3.5, 'Monster FE high': 7.0},
    'S':       {'Tiny risk high': 0.0, 'Normal/base': 1.25, 'Real FE high': 4.0, 'Monster FE high': 8.0},
}
SEED = 42


def _base_events(trades, features):
    """One row per (symbol, entry_ts): the canonical training event table.
    Built from the FLAT/LSF1/shadow_orange_any view, matching the packet."""
    base = trades[(trades.strategy == 'Base practical low-so-far 1%') &
                  (trades.exit_rule == 'shadow_orange_any_5m') &
                  (trades.risk_model == 'LSF1')].sort_values(['symbol', 'entry_ts']).drop_duplicates(['symbol', 'entry_ts']).copy()
    if base.empty:  # fallback if that exact view is unavailable
        base = trades.sort_values(['symbol', 'entry_ts']).drop_duplicates(['symbol', 'entry_ts']).copy()
    for f in features:
        if f not in base:
            base[f] = 0
        base[f] = pd.to_numeric(base[f], errors='coerce').replace([np.inf, -np.inf], np.nan).fillna(0)
    base['tiny_label'] = (base.offered_mfe_pct < 0.02).astype(int)
    base['real_label'] = (base.offered_mfe_pct >= 0.05).astype(int)
    base['monster_label'] = (base.offered_mfe_pct >= 0.10).astype(int)
    return base


def _assign_buckets(pt, pr, pm, cut):
    b = np.full(len(pt), 'Normal/base', object)
    im = (pm >= cut['MONSTER_CUT']) & (pt <= cut['TINY_MED'])
    ir = (~im) & (pr >= cut['REAL_CUT']) & (pt <= cut['TINY_MED'])
    it = (~im) & (~ir) & ((pt >= cut['TINY_HIGH']) | (pr <= cut['REAL_LOW']))
    b[im] = 'Monster FE high'; b[ir] = 'Real FE high'; b[it] = 'Tiny risk high'
    return b


def run_ml(trades, mldir, engine, log=print):
    """trades: combined daily-booster trade rows (all exit rules / sizes).
    mldir: output Path for ML artifacts. engine: gola_core_engine (for FEATURES).
    Returns (scored_trades_all_size_modes, base_events_with_buckets, summary_dict)."""
    mldir = Path(mldir); mldir.mkdir(parents=True, exist_ok=True)
    art = mldir / 'ml_model_artifacts'; art.mkdir(exist_ok=True)
    FEATURES = list(engine.FEATURES)
    base = _base_events(trades, FEATURES)
    pd.Series(FEATURES, name='feature').to_csv(mldir / 'ml_feature_list.csv', index=False)

    n_sym = int(base.symbol.nunique())
    label_specs = {
        'tiny_label':    ('p_tiny',    RandomForestClassifier(n_estimators=500, max_depth=6, min_samples_leaf=6, random_state=11, n_jobs=-1, class_weight='balanced_subsample')),
        'real_label':    ('p_real',    ExtraTreesClassifier(n_estimators=500, max_depth=7, min_samples_leaf=5, random_state=22, n_jobs=-1, class_weight='balanced')),
        'monster_label': ('p_monster', ExtraTreesClassifier(n_estimators=600, max_depth=7, min_samples_leaf=4, random_state=33, n_jobs=-1, class_weight='balanced')),
    }

    # ----------------------- A. RESEARCH OOF --------------------------------
    base[['p_tiny', 'p_real', 'p_monster']] = np.nan
    base['ml_bucket'] = 'Normal/base'
    base['oof_fold'] = -1
    fold_metrics = []
    n_splits = min(5, max(2, n_sym))
    did_oof = n_sym >= 2 and len(base) >= 10
    if did_oof:
        folds = GroupKFold(n_splits=n_splits)
        for fold, (tri, tei) in enumerate(folds.split(base, groups=base.symbol), 1):
            trn = base.iloc[tri]; tst = base.iloc[tei]
            fold_preds = {}; train_preds = {}
            for lab, (pcol, clf) in label_specs.items():
                if trn[lab].nunique() < 2:
                    pred = np.repeat(float(trn[lab].mean()), len(tst)); trp = np.repeat(float(trn[lab].mean()), len(trn))
                else:
                    from sklearn.base import clone
                    c = clone(clf); c.fit(trn[FEATURES], trn[lab])
                    pred = c.predict_proba(tst[FEATURES])[:, 1]; trp = c.predict_proba(trn[FEATURES])[:, 1]
                base.loc[base.index[tei], pcol] = pred
                fold_preds[pcol] = pred; train_preds[pcol] = trp
                y = tst[lab].values
                fold_metrics.append({'fold': fold, 'target': lab, 'test_N': len(tst), 'test_symbols': tst.symbol.nunique(),
                                     'pos_rate': float(y.mean()),
                                     'AUC': roc_auc_score(y, pred) if len(np.unique(y)) > 1 else np.nan,
                                     'AP': average_precision_score(y, pred) if len(np.unique(y)) > 1 else np.nan})
            trp = pd.DataFrame(train_preds)
            cut = {'MONSTER_CUT': float(np.quantile(trp.p_monster, 0.88)), 'REAL_CUT': float(np.quantile(trp.p_real, 0.70)),
                   'TINY_HIGH': float(np.quantile(trp.p_tiny, 0.70)), 'TINY_MED': float(np.quantile(trp.p_tiny, 0.50)),
                   'REAL_LOW': float(np.quantile(trp.p_real, 0.25))}
            base.loc[base.index[tei], 'ml_bucket'] = _assign_buckets(fold_preds['p_tiny'], fold_preds['p_real'], fold_preds['p_monster'], cut)
            base.loc[base.index[tei], 'oof_fold'] = fold
    else:
        log('  [ml] too few symbols/events for GroupKFold OOF; research-OOF skipped, frozen path still runs.')

    base.to_csv(mldir / 'ml_oof_predictions.csv', index=False)
    pd.DataFrame(fold_metrics).to_csv(mldir / 'ml_oof_fold_metrics.csv', index=False)

    # OOF bucket quality
    bq = []
    for b, g in base.groupby('ml_bucket'):
        r = pd.to_numeric(g.get('R', pd.Series(dtype=float)), errors='coerce')
        bq.append({'bucket': b, 'N': len(g), 'tiny_rate': float((g.offered_mfe_pct < .02).mean()),
                   'real_rate': float((g.offered_mfe_pct >= .05).mean()), 'monster_rate': float((g.offered_mfe_pct >= .10).mean()),
                   'median_offered': float(g.offered_mfe_pct.median()), 'mean_offered': float(g.offered_mfe_pct.mean()),
                   'avg_R_flat': float(r.mean()) if len(r.dropna()) else np.nan})
    pd.DataFrame(bq).to_csv(mldir / 'ml_bucket_metrics.csv', index=False)

    # ----------------------- B. FROZEN DEPLOYMENT ---------------------------
    final_models = {}; final_scored = base.copy(); fi_rows = []
    for lab, (pcol, clf) in label_specs.items():
        from sklearn.base import clone
        c = clone(clf)
        if base[lab].nunique() < 2:
            final_scored[pcol] = float(base[lab].mean())
        else:
            c.fit(base[FEATURES], base[lab]); final_models[lab] = c
            final_scored[pcol] = c.predict_proba(base[FEATURES])[:, 1]
            for f, imp in zip(FEATURES, c.feature_importances_):
                fi_rows.append({'target': lab, 'feature': f, 'importance': float(imp)})
    pd.DataFrame(fi_rows).to_csv(mldir / 'ml_feature_importance.csv', index=False)

    if 'p_monster' in final_scored and final_scored.p_monster.notna().any():
        final_cut = {'MONSTER_CUT': float(final_scored.p_monster.quantile(.90)), 'REAL_CUT': float(final_scored.p_real.quantile(.75)),
                     'TINY_HIGH': float(final_scored.p_tiny.quantile(.70)), 'TINY_MED': float(final_scored.p_tiny.quantile(.50)),
                     'REAL_LOW': float(final_scored.p_real.quantile(.25))}
    else:
        final_cut = {'MONSTER_CUT': 1.0, 'REAL_CUT': 1.0, 'TINY_HIGH': 1.0, 'TINY_MED': 0.0, 'REAL_LOW': 0.0}

    meta_final = {'model_type': 'FINAL_deployment_all_symbols', 'trained_on_all_symbols': True,
                  'feature_columns': FEATURES, 'abs_cutoffs': final_cut, 'size_presets': SIZE_PRESETS,
                  'n_symbols': n_sym, 'n_candidates': int(len(base)),
                  'engine': engine.snapshot(),
                  'notes': 'No training happens in deployment scoring. Load these artifacts only.'}
    for lab, m in final_models.items():
        joblib.dump(m, art / f'frozen_{lab}.joblib')
    joblib.dump(meta_final, art / 'frozen_meta.joblib')
    (art / 'frozen_model_contract.json').write_text(json.dumps(meta_final, indent=2, default=str), encoding='utf-8')

    train_cfg = {'seed': SEED, 'n_splits': n_splits, 'did_oof': bool(did_oof), 'n_symbols': n_sym, 'n_base_events': int(len(base)),
                 'label_defs': {'tiny': 'offered_mfe_pct < 0.02', 'real': 'offered_mfe_pct >= 0.05', 'monster': 'offered_mfe_pct >= 0.10'},
                 'features': FEATURES, 'size_presets': SIZE_PRESETS, 'final_cutoffs': final_cut,
                 'models': {'tiny': 'RandomForest(500,d6,leaf6,balanced_subsample)',
                            'real': 'ExtraTrees(500,d7,leaf5,balanced)', 'monster': 'ExtraTrees(600,d7,leaf4,balanced)'}}
    (mldir / 'ml_training_config.json').write_text(json.dumps(train_cfg, indent=2, default=str), encoding='utf-8')

    # ---- FROZEN-ONLY scoring pass over ALL trades (loads artifacts only) ----
    models, feats, cutoffs = _load_frozen(art)
    scored = _score_with_frozen(trades, models, feats, cutoffs, SIZE_PRESETS)
    scored.to_csv(mldir / 'ml_all_trades_frozen_scored.csv', index=False)

    _write_oos_report(mldir, base, pd.DataFrame(fold_metrics), pd.DataFrame(bq), did_oof, n_sym, log)
    _write_leakage_audit(mldir)

    summary = {'n_symbols': n_sym, 'n_base_events': int(len(base)), 'did_oof': bool(did_oof),
               'bucket_counts': base.ml_bucket.value_counts().to_dict()}
    return scored, base, summary


def _load_frozen(art):
    art = Path(art); meta = joblib.load(art / 'frozen_meta.joblib')
    models = {}
    for lab in ['tiny_label', 'real_label', 'monster_label']:
        p = art / f'frozen_{lab}.joblib'
        models[lab] = joblib.load(p) if p.exists() else None
    return models, list(meta['feature_columns']), dict(meta['abs_cutoffs'])


def _score_with_frozen(trades, models, feats, cutoffs, size_presets):
    scored = trades.copy()
    for f in feats:
        if f not in scored.columns:
            scored[f] = 0.0
        scored[f] = pd.to_numeric(scored[f], errors='coerce').replace([np.inf, -np.inf], np.nan).fillna(0.0)
    X = scored[feats].astype(float)
    for lab, pcol in [('tiny_label', 'p_tiny'), ('real_label', 'p_real'), ('monster_label', 'p_monster')]:
        scored[pcol] = models[lab].predict_proba(X)[:, 1] if models.get(lab) is not None else 0.0
    b = _assign_buckets(scored.p_tiny.values, scored.p_real.values, scored.p_monster.values, cutoffs)
    scored['ml_bucket'] = b
    parts = []
    for mode, sizes in size_presets.items():
        d = scored.copy(); d['size_mode'] = mode
        d['size_mult'] = d.ml_bucket.map(sizes).astype(float)
        d['sized_R'] = pd.to_numeric(d.R, errors='coerce') * d.size_mult
        d['sized_ret_pct'] = pd.to_numeric(d.ret_pct, errors='coerce') * d.size_mult
        parts.append(d)
    return pd.concat(parts, ignore_index=True)


def _write_oos_report(mldir, base, fold_metrics, bq, did_oof, n_sym, log):
    lines = ['# ML OOS / OOF Report', '']
    lines.append(f'- Symbols: {n_sym}')
    lines.append(f'- Base training events: {len(base)}')
    lines.append(f'- Research OOF performed: {did_oof} (GroupKFold by symbol)')
    lines.append('')
    if len(fold_metrics):
        lines.append('## OOF fold AUC/AP (held-out folds only)')
        lines.append(fold_metrics.groupby('target')[['AUC', 'AP']].mean().round(4).to_markdown())
        lines.append('')
    lines.append('## OOF bucket quality')
    if len(bq):
        lines.append(bq.round(4).to_markdown(index=False))
    lines.append('')
    lines.append('Buckets are expected to monotonically increase median offered MFE from '
                 'Tiny risk high -> Normal/base -> Real FE high -> Monster FE high. '
                 'If they do not on this slice, treat sizing alpha as unproven and widen the universe.')
    (mldir / 'ml_oos_report.md').write_text('\n'.join(lines), encoding='utf-8')


def _write_leakage_audit(mldir):
    txt = """# ML Leakage Audit

## Features (causal / detection-time only)
- All features are computed from the developing daily HA shadow state at the
  detection minute (range expansion so-far, close location so-far, volume pace
  so-far, shadow ADX/DI, prior-completed 2h alignment, prior-day ATR/range/gap).
- No feature uses the trade outcome, the realized exit, the offered MFE, the
  campaign future, or any bar after the detection timestamp.

## Labels (future outcome used for LABEL CREATION ONLY)
- tiny/real/monster labels are derived from offered_mfe_pct (a future quantity).
- This is legitimate for supervised label construction. The future quantity is
  NEVER added to the feature matrix X.

## Train/test separation
- Research path: GroupKFold by SYMBOL. A symbol is never in both train and test
  of the same fold. Out-of-fold predictions only.
- Bucket thresholds in each fold are computed from TRAIN-fold predictions only,
  then applied to the held-out fold. Validation/test data is not used to pick
  thresholds and then reported as clean.
- Deployment path: final models trained on all base events, persisted, then a
  separate frozen-only scoring pass with no training.

## Known caveats
- offered_mfe_pct is measured to the confirmed-orange next-open fallback window,
  which is itself causal (the orange must complete before the exit open).
- On tiny universes OOF is skipped (documented in ml_oos_report.md); only the
  frozen path runs and its in-sample fit must not be read as OOS.
"""
    (mldir / 'ml_leakage_audit.md').write_text(txt, encoding='utf-8')
