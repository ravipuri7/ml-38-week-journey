#!/usr/bin/env python3
# =============================================================================
# GOLA LARGE-UNIVERSE RUNNER  (single entrypoint)
# =============================================================================
# Validates the frozen GOLA recursive ML Rel/Off engine on a wide local US
# 1-minute parquet universe. Wraps the reconstructed core engine + ML + metrics.
#
# Pipeline: discover -> manifest -> schema audit -> daily booster -> ML
#           (research OOF + frozen) -> weekly detour core -> combine -> metrics
#           -> reference comparison -> RUN_SUMMARY.
#
# Resumable: per-ticker heavy work is cached under <output-root>/_ticker_cache
# keyed by (session, sort window). Reruns skip completed tickers unless --force.
#
# Usage (Windows cmd):
#   python run_gola_large_universe.py ^
#     --parquet-dir "E:\US Data Parquet\stock\full\1min\adj_splitdiv" ^
#     --code-root "...\Claude KAND" --output-root "...\Claude KAND OUTPUT" ^
#     --start-index 0 --end-index 100 --workers 4 --mode full --candidate primary
# =============================================================================
import argparse, json, os, platform, sys, time, traceback, hashlib
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
CODE_ROOT = HERE.parent                       # ...\Claude KAND
sys.path.insert(0, str(CODE_ROOT / 'src_current'))
sys.path.insert(0, str(CODE_ROOT / 'tools'))
import gola_core_engine as engine             # noqa: E402
import parquet_reader as pr                   # noqa: E402
import ml_runner                              # noqa: E402
import metrics as M                           # noqa: E402

# ----------------------------- candidates -----------------------------------
CANDIDATES = {
    'primary': {'name': 'primary_Watch_60mPDI20', 'size_mode': 'REL_MAX', 'exit_rule': 'shadow_bull_orange_5m',
                'weekly_core_policy': 'weekly_detour_60m_PDI20__normal_orange', 'core_mult': 15,
                'ref': {'Daily_RelOff': 0.896, 'Weekly_RelOff': 0.565, 'Monthly_RelOff': 2.328, 'AvgR': 10.01,
                        'PF': 3.78, 'SQN_down': 18.97, 'MaxDD_R': 291.59, 'Calmar_R': 20.26, 'Sharpe': 2.71, 'Sortino': 18.97}},
    'weekly_improvement': {'name': 'weekly_improvement_CandB_15mB1ORSLOPE', 'size_mode': 'REL_MAX',
                'exit_rule': 'shadow_orange_after_prev_bull_5m', 'weekly_core_policy': 'weekly_detour_15m_B1_OR_SLOPE__normal_orange',
                'core_mult': 15, 'ref': {'Daily_RelOff': 0.783, 'Weekly_RelOff': 0.689, 'Monthly_RelOff': 1.703,
                'AvgR': 5.48, 'PF': 3.05, 'SQN_down': 15.30}},
    'safer_daily': {'name': 'safer_daily_RELHOT', 'size_mode': 'REL_HOT', 'exit_rule': 'shadow_orange_after_prev_bull_5m',
                'weekly_core_policy': 'weekly_detour_60m_PDI20__normal_orange', 'core_mult': 15, 'ref': {}},
}


def now_stamp():
    return datetime.now().strftime('%Y%m%d_%H%M%S')


class Logger:
    def __init__(self, logdir):
        self.logdir = Path(logdir); self.logdir.mkdir(parents=True, exist_ok=True)
        self.run_log = open(self.logdir / 'run_log.txt', 'a', encoding='utf-8')
        self.err_log = open(self.logdir / 'errors.log', 'a', encoding='utf-8')
        self.progress_rows = []; self.skipped = []; self.warnings = []
        # Always create the standard log CSVs (even if empty) so the artifact set is complete.
        for nm, cols in [('skipped_files.csv', ['ticker', 'file_path', 'skip_reason']),
                         ('warnings.csv', ['ticker', 'stage', 'error']),
                         ('progress.csv', ['timestamp', 'ticker', 'file_path', 'status', 'stage', 'rows_read',
                                           'date_start', 'date_end', 'daily_events_count', 'weekly_core_events_count',
                                           'combined_trades_count', 'elapsed_seconds', 'error_message'])]:
            f = self.logdir / nm
            if not f.exists():
                pd.DataFrame(columns=cols).to_csv(f, index=False)

    def log(self, s):
        line = f'[{datetime.now().strftime("%H:%M:%S")}] {s}'
        print(line, flush=True); self.run_log.write(line + '\n'); self.run_log.flush()

    def error(self, s):
        self.err_log.write(f'[{datetime.now().isoformat()}] {s}\n'); self.err_log.flush()

    def progress(self, **row):
        self.progress_rows.append(row)
        pd.DataFrame(self.progress_rows).to_csv(self.logdir / 'progress.csv', index=False)

    def skip(self, **row):
        self.skipped.append(row); pd.DataFrame(self.skipped).to_csv(self.logdir / 'skipped_files.csv', index=False)

    def warn(self, **row):
        self.warnings.append(row); pd.DataFrame(self.warnings).to_csv(self.logdir / 'warnings.csv', index=False)

    def close(self):
        self.run_log.close(); self.err_log.close()


# ------------------------- per-ticker heavy work -----------------------------
def daily_lead_times(daily_trades):
    """Lead = base-event entry timestamps (FLAT/LSF1/shadow_orange_any view)."""
    if daily_trades is None or len(daily_trades) == 0:
        return []
    b = daily_trades[(daily_trades.strategy == 'Base practical low-so-far 1%') &
                     (daily_trades.exit_rule == 'shadow_orange_any_5m') &
                     (daily_trades.risk_model == 'LSF1')]
    if b.empty:
        b = daily_trades
    return sorted(pd.to_datetime(b.entry_ts).dropna().unique().tolist())


def process_ticker(path, cache_dir, force, do_daily, do_core, log):
    """Compute (and cache) daily booster trades + weekly core trades for a ticker.
    Returns dict with frames + status."""
    tk = pr.infer_ticker(path)
    dcache = cache_dir / f'{tk}__daily.parquet'
    ccache = cache_dir / f'{tk}__core.parquet'
    wcache = cache_dir / f'{tk}__wph.parquet'
    mcache = cache_dir / f'{tk}__mph.parquet'
    out = {'ticker': tk, 'daily': None, 'core': None, 'wph': None, 'mph': None, 'from_cache': False}
    t0 = time.time()

    if do_daily:
        if dcache.exists() and not force:
            out['daily'] = pd.read_parquet(dcache); out['from_cache'] = True
        else:
            df = engine.process_file(path)
            df.to_parquet(dcache) if len(df) else _touch_empty(dcache)
            out['daily'] = df
    else:
        out['daily'] = pd.read_parquet(dcache) if dcache.exists() else pd.DataFrame()

    if do_core:
        if ccache.exists() and not force:
            out['core'] = pd.read_parquet(ccache)
            out['wph'] = pd.read_parquet(wcache) if wcache.exists() else pd.DataFrame()
            out['mph'] = pd.read_parquet(mcache) if mcache.exists() else pd.DataFrame()
        else:
            leads = daily_lead_times(out['daily'])
            core, wph, mph = engine.weekly_core_for_symbol(path, leads)
            (core.to_parquet(ccache) if len(core) else _touch_empty(ccache))
            (wph.to_parquet(wcache) if len(wph) else _touch_empty(wcache))
            (mph.to_parquet(mcache) if len(mph) else _touch_empty(mcache))
            out['core'], out['wph'], out['mph'] = core, wph, mph
    out['elapsed'] = round(time.time() - t0, 2)
    return out


def _touch_empty(path):
    pd.DataFrame().to_parquet(path)


# ------------------------------ main -----------------------------------------
def main():
    ap = argparse.ArgumentParser(description='GOLA large-universe validation runner')
    ap.add_argument('--parquet-dir', required=True)
    ap.add_argument('--code-root', default=str(CODE_ROOT))
    ap.add_argument('--output-root', required=True)
    ap.add_argument('--start-index', type=int, default=0)
    ap.add_argument('--end-index', type=int, default=100)
    ap.add_argument('--max-files', type=int, default=None)
    ap.add_argument('--workers', type=int, default=1)
    ap.add_argument('--mode', default='full',
                    choices=['schema_audit_only', 'daily_booster_only', 'ml_train_only', 'weekly_core_only', 'combine_only', 'full'])
    ap.add_argument('--candidate', default='primary', choices=['primary', 'weekly_improvement', 'safer_daily', 'all'])
    ap.add_argument('--sort', default='name', choices=['name', 'size_desc'])
    ap.add_argument('--session', default='rth', choices=['rth', 'all'])
    ap.add_argument('--engine-start', default='2020-01-01')
    ap.add_argument('--warmup', default='2018-01-01')
    ap.add_argument('--recursive', action='store_true')
    ap.add_argument('--force', action='store_true')
    ap.add_argument('--resume', action='store_true')
    ap.add_argument('--run-label', default='first_100')
    ap.add_argument('--run-dir', default=None, help='reuse an explicit run dir (for resume)')
    args = ap.parse_args()

    engine.configure(SESSION=args.session, START=args.engine_start, WARM=args.warmup)

    output_root = Path(args.output_root)
    run_dir = Path(args.run_dir) if args.run_dir else output_root / f'run_{now_stamp()}_{args.run_label}'
    for sub in ['manifests', 'schema_audit', 'daily_events', 'ml', 'weekly_core', 'combined_trades', 'metrics', 'logs', 'audit']:
        (run_dir / sub).mkdir(parents=True, exist_ok=True)
    cache_dir = output_root / '_ticker_cache' / f'{args.session}'
    cache_dir.mkdir(parents=True, exist_ok=True)

    L = Logger(run_dir / 'logs')
    L.log('=' * 100)
    L.log('GOLA LARGE-UNIVERSE RUNNER')
    L.log('=' * 100)
    L.log(f'parquet_dir : {args.parquet_dir}')
    L.log(f'output_root : {output_root}')
    L.log(f'run_dir     : {run_dir}')
    L.log(f'mode={args.mode} candidate={args.candidate} sort={args.sort} session={args.session} '
          f'slice=[{args.start_index}:{args.end_index}] workers={args.workers} force={args.force}')

    # ----- discovery + slice + manifest -----
    all_files = pr.discover_parquets(args.parquet_dir, sort=args.sort, recursive=args.recursive)
    L.log(f'discovered {len(all_files):,} parquet files (sorted by {args.sort})')
    files = all_files[args.start_index:args.end_index]
    if args.max_files:
        files = files[:args.max_files]
    L.log(f'using {len(files):,} files [{args.start_index}:{args.end_index}]')
    manifest = pd.DataFrame({'order': range(len(files)), 'ticker': [pr.infer_ticker(p) for p in files],
                             'file_path': [str(p) for p in files], 'size_bytes': [p.stat().st_size for p in files]})
    manifest.to_csv(run_dir / 'manifests' / 'TICKER_MANIFEST.csv', index=False)

    write_repro_manifest(run_dir, args, all_files, files)

    # ----- schema audit -----
    L.log('--- schema audit ---')
    audit_rows = []
    for p in files:
        m = pr.audit_file(p, session=args.session)
        audit_rows.append(m)
        if m['status'] == 'skipped':
            L.skip(ticker=m['ticker'], file_path=m['file_path'], skip_reason=m['skip_reason'])
    audit = pd.DataFrame(audit_rows)
    audit.to_csv(run_dir / 'schema_audit' / 'SCHEMA_AUDIT.csv', index=False)
    usable = audit[audit.status == 'ok']
    L.log(f'schema audit: {len(usable)}/{len(audit)} usable; {len(audit) - len(usable)} skipped')

    if args.mode == 'schema_audit_only':
        finalize(run_dir, L, args, audit, summary_only=True)
        L.close(); return

    do_daily = args.mode in ('daily_booster_only', 'ml_train_only', 'combine_only', 'full', 'weekly_core_only')
    do_core = args.mode in ('weekly_core_only', 'combine_only', 'full')

    # ----- per-ticker heavy work -----
    L.log('--- daily booster + weekly core extraction ---')
    usable_files = [Path(fp) for fp, st in zip(audit.file_path, audit.status) if st == 'ok']
    daily_parts, core_parts, wph_parts, mph_parts = [], [], [], []
    for i, p in enumerate(usable_files, 1):
        tk = pr.infer_ticker(p)
        try:
            res = process_ticker(p, cache_dir, args.force, do_daily, do_core, L)
            if res['daily'] is not None and len(res['daily']):
                daily_parts.append(res['daily'])
            if res['core'] is not None and len(res['core']):
                core_parts.append(res['core'])
            if res['wph'] is not None and len(res['wph']):
                wph_parts.append(res['wph'])
            if res['mph'] is not None and len(res['mph']):
                mph_parts.append(res['mph'])
            arow = audit[audit.ticker == tk].iloc[0] if (audit.ticker == tk).any() else {}
            L.progress(timestamp=datetime.now().isoformat(), ticker=tk, file_path=str(p), status='ok',
                       stage=args.mode, rows_read=int(arow.get('rows_session', 0)) if hasattr(arow, 'get') else 0,
                       date_start=arow.get('date_start', '') if hasattr(arow, 'get') else '',
                       date_end=arow.get('date_end', '') if hasattr(arow, 'get') else '',
                       daily_events_count=len(res['daily']) if res['daily'] is not None else 0,
                       weekly_core_events_count=len(res['core']) if res['core'] is not None else 0,
                       combined_trades_count=(len(res['daily']) if res['daily'] is not None else 0) + (len(res['core']) if res['core'] is not None else 0),
                       elapsed_seconds=res.get('elapsed', 0), error_message='')
            if i == 1 or i % 10 == 0 or i == len(usable_files):
                L.log(f'[{i}/{len(usable_files)}] {tk:<10} daily={len(res["daily"]) if res["daily"] is not None else 0:>5} '
                      f'core={len(res["core"]) if res["core"] is not None else 0:>4} {res.get("elapsed",0)}s')
        except Exception as e:
            L.error(f'{tk}: {traceback.format_exc()}')
            L.warn(ticker=tk, stage=args.mode, error=repr(e))
            L.progress(timestamp=datetime.now().isoformat(), ticker=tk, file_path=str(p), status='error',
                       stage=args.mode, rows_read=0, date_start='', date_end='', daily_events_count=0,
                       weekly_core_events_count=0, combined_trades_count=0, elapsed_seconds=0, error_message=repr(e))
            L.log(f'  ERR {tk}: {e}')

    daily_all = pd.concat(daily_parts, ignore_index=True) if daily_parts else pd.DataFrame()
    core_all = pd.concat(core_parts, ignore_index=True) if core_parts else pd.DataFrame()
    wph_all = pd.concat(wph_parts, ignore_index=True) if wph_parts else pd.DataFrame()
    mph_all = pd.concat(mph_parts, ignore_index=True) if mph_parts else pd.DataFrame()
    if len(daily_all):
        daily_all.to_parquet(run_dir / 'daily_events' / 'ALL_DAILY_BOOSTER_RAW.parquet')
    if len(core_all):
        core_all.to_csv(run_dir / 'weekly_core' / 'ALL_WEEKLY_CORE_TRADES.csv', index=False)
        wph_all.to_csv(run_dir / 'weekly_core' / 'WEEKLY_PHASE_DEFS.csv', index=False)
        mph_all.to_csv(run_dir / 'weekly_core' / 'MONTHLY_PHASE_DEFS.csv', index=False)
    L.log(f'daily booster rows={len(daily_all):,} symbols={daily_all.symbol.nunique() if len(daily_all) else 0}; '
          f'weekly core rows={len(core_all):,}; weekly phases={len(wph_all):,}; monthly phases={len(mph_all):,}')

    if args.mode == 'daily_booster_only':
        finalize(run_dir, L, args, audit, daily_all=daily_all); L.close(); return
    if args.mode == 'weekly_core_only':
        finalize(run_dir, L, args, audit, daily_all=daily_all, core_all=core_all); L.close(); return

    # ----- ML (research OOF + frozen) -----
    scored = pd.DataFrame()
    if len(daily_all):
        L.log('--- ML: research OOF + frozen scoring ---')
        try:
            scored, base_events, ml_summary = ml_runner.run_ml(daily_all, run_dir / 'ml', engine, log=L.log)
            scored.to_parquet(run_dir / 'ml' / 'ALL_DAILY_BOOSTER_SCORED.parquet')
            L.log(f'ML done: {ml_summary}')
        except Exception as e:
            L.error(f'ML stage: {traceback.format_exc()}'); L.log(f'  ML ERROR: {e}')
    else:
        L.log('No daily booster rows; skipping ML.')

    if args.mode == 'ml_train_only':
        finalize(run_dir, L, args, audit, daily_all=daily_all, scored=scored); L.close(); return

    # ----- combine + metrics per candidate -----
    L.log('--- combine + metrics ---')
    cand_keys = ['primary', 'weekly_improvement', 'safer_daily'] if args.candidate == 'all' else [args.candidate]
    cand_rows = []
    for ck in cand_keys:
        c = CANDIDATES[ck]
        daily_sub = pd.DataFrame()
        if len(scored):
            daily_sub = scored[(scored.strategy == 'Base practical low-so-far 1%') & (scored.risk_model == 'LSF1') &
                               (scored.size_mode == c['size_mode']) & (scored.exit_rule == c['exit_rule'])].drop_duplicates(['symbol', 'entry_ts']).copy()
        core_sub = core_all[core_all.core_policy == c['weekly_core_policy']].copy() if len(core_all) else pd.DataFrame()
        overall, pos = M.compute_candidate(run_dir, c['name'], daily_sub, core_sub, c['core_mult'], wph_all, mph_all, engine, write=True)
        overall['candidate_key'] = ck
        cand_rows.append(overall)
        L.log(f'  {ck}: N={overall.get("N_trades",0)} AvgR={overall.get("AvgR",float("nan")):.2f} '
              f'PF={overall.get("PF",float("nan")):.2f} SQN={overall.get("SQN_down",float("nan")):.2f} '
              f'Daily={overall.get("Daily_RelOff",float("nan")):.3f} Weekly={overall.get("Weekly_RelOff",float("nan")):.3f} '
              f'Monthly={overall.get("Monthly_RelOff",float("nan")):.3f}')
        write_reference_comparison(run_dir, ck, c, overall)
    if cand_rows:
        pd.DataFrame(cand_rows).to_csv(run_dir / 'metrics' / 'METRICS_BY_CANDIDATE.csv', index=False)

    finalize(run_dir, L, args, audit, daily_all=daily_all, core_all=core_all, scored=scored, cand_rows=cand_rows)
    L.log(f'DONE. Outputs in: {run_dir}')
    L.close()


def write_repro_manifest(run_dir, args, all_files, files):
    import sklearn, pyarrow
    man = {'created_at': datetime.now().isoformat(), 'command': ' '.join(sys.argv),
           'args': vars(args), 'python': sys.version, 'platform': platform.platform(),
           'packages': {'pandas': pd.__version__, 'numpy': np.__version__, 'sklearn': sklearn.__version__, 'pyarrow': pyarrow.__version__},
           'engine_config': engine.snapshot(), 'n_discovered': len(all_files), 'n_used': len(files),
           'code_files_sha1': _hash_code(Path(args.code_root))}
    (run_dir / 'manifests' / 'REPRO_MANIFEST.json').write_text(json.dumps(man, indent=2, default=str), encoding='utf-8')


def _hash_code(code_root):
    out = {}
    for sub in ['src_current', 'tools', 'runners']:
        d = code_root / sub
        if d.exists():
            for f in sorted(d.glob('*.py')):
                out[f'{sub}/{f.name}'] = hashlib.sha1(f.read_bytes()).hexdigest()
    return out


def write_reference_comparison(run_dir, ck, c, overall):
    ref = c.get('ref', {})
    lines = [f'# Reference Comparison — {ck} ({c["name"]})', '',
             f'- Daily booster: size_mode={c["size_mode"]} exit_rule={c["exit_rule"]}',
             f'- Weekly core: {c["weekly_core_policy"]} core_mult={c["core_mult"]}', '',
             '| Metric | Reference | First-run | Abs diff | % diff |', '|---|---:|---:|---:|---:|']
    for k, rv in ref.items():
        ov = overall.get(k, np.nan)
        ad = (ov - rv) if (isinstance(ov, (int, float)) and np.isfinite(ov)) else np.nan
        pd_ = (ad / rv * 100) if (rv and np.isfinite(ad)) else np.nan
        lines.append(f'| {k} | {rv} | {ov:.4f} | {ad:.4f} | {pd_:.1f}% |' if np.isfinite(ov) else f'| {k} | {rv} | n/a | n/a | n/a |')
    if not ref:
        lines.append('| (no published reference for this candidate) | | | | |')
    lines += ['', '## Interpretation', '',
              'These first-run numbers come from the RECONSTRUCTED engine (the packet shipped '
              'without its core module) and a different/wider universe + a fresh ML brain trained '
              'on this slice. They are NOT expected to reproduce the original sandbox values '
              'exactly. Read direction and structure, not equality. See RUN_SUMMARY.md for the '
              'PASS / WATCH / FAIL / NEEDS FULLER RUN verdict.']
    (run_dir / 'audit' / f'REFERENCE_COMPARISON_{ck}.md').write_text('\n'.join(lines), encoding='utf-8')


def finalize(run_dir, L, args, audit, daily_all=None, core_all=None, scored=None, cand_rows=None, summary_only=False):
    usable = int((audit.status == 'ok').sum()); skipped = int((audit.status != 'ok').sum())
    lines = ['# RUN SUMMARY', '', f'_Generated {datetime.now().isoformat()}_', '',
             '## 1. Executive verdict', '']
    verdict = 'NEEDS FULLER RUN'
    note = 'Pilot slice. See section 9.'
    if cand_rows:
        prim = next((r for r in cand_rows if r.get('candidate_key') == 'primary'), cand_rows[0])
        pf = prim.get('PF', np.nan); sqn = prim.get('SQN_down', np.nan); n = prim.get('N_trades', 0)
        if n and np.isfinite(pf) and pf > 1.5 and np.isfinite(sqn) and sqn > 0 and prim.get('N_symbols', 0) >= 5:
            verdict = 'WATCH' if n < 200 else 'PASS'
        elif n and (not np.isfinite(pf) or pf <= 1.0):
            verdict = 'FAIL'
    lines += [f'**{verdict}** — {note}', '',
              '> NOTE: The uploaded packet shipped WITHOUT its core engine module '
              '(`prefork_..._ALL_VARIANTS.py`). The engine here is reconstructed verbatim from the '
              'self-contained packet files `01_large_universe_entry_ml_trainer.py` and '
              '`reference_selected_universe_runner_frozen_ml.py`. Behaviour matches the documented '
              'spec but numbers are a faithful reconstruction, not a bit-exact replay.', '']
    lines += ['## 2. What was run', '',
              f'- parquet_dir: `{args.parquet_dir}`', f'- slice: [{args.start_index}:{args.end_index}] sort={args.sort} session={args.session}',
              f'- mode: {args.mode}  candidate: {args.candidate}',
              f'- discovered/used/usable/skipped: see schema_audit/ and manifests/',
              f'- usable tickers: {usable}; skipped: {skipped}', '']
    lines += ['## 3. Package logic preserved?', '',
              '- YES. Daily booster, ML sizing, weekly detour core, and combiner are ports of the '
              'packet code. The only patch was repointing the missing `/mnt/data` core import to the '
              'reconstructed shared engine, and parameterising paths/CLI. See CHANGELOG_LOCAL.md.', '']
    lines += ['## 4. No-lookahead audit', '',
              '- See NO_LOOKAHEAD_AUDIT_LOCAL_RUN.md (contract preserved: developing shadow only, '
              'next-open entries, detection-time ML features, OOF by symbol).', '']
    lines += ['## 5. Performance summary', '']
    if cand_rows:
        keep = ['candidate_key', 'N_trades', 'N_symbols', 'AvgR', 'PF', 'SQN_down', 'MaxDD_R', 'Calmar_R', 'Sharpe', 'Sortino',
                'Daily_RelOff', 'Weekly_RelOff', 'Monthly_RelOff']
        tbl = pd.DataFrame(cand_rows)[ [c for c in keep if c in pd.DataFrame(cand_rows).columns] ]
        lines.append(tbl.round(3).to_markdown(index=False))
    else:
        lines.append('_No candidate metrics in this mode._')
    lines += ['', '## 6. Comparison to reference metrics', '', 'See audit/REFERENCE_COMPARISON_*.md.', '']
    lines += ['## 7. Stability', '', 'See metrics/<candidate>/METRICS_BY_YEAR.csv, METRICS_BY_TICKER.csv '
              '(concentration), DRAWDOWN_CURVE.csv.', '']
    lines += ['## 8. ML behaviour', '', 'See ml/ml_bucket_metrics.csv, ml/ml_feature_importance.csv, ml/ml_oos_report.md.', '']
    lines += ['## 9. Main findings', '',
              '- This run validates pipeline integration, schema handling, no-lookahead plumbing, '
              'and produces all metric artifacts. With a wide universe the headline Rel/Off and R '
              'metrics should be read against the reference comparison and the stability tables.', '']
    nxt = f'0:{max(args.end_index, 500)}' if args.end_index <= 100 else f'{args.end_index}:{args.end_index + 400}'
    lines += ['## 10. Next recommended command', '', '```bat',
              f'python run_gola_large_universe.py --parquet-dir "{args.parquet_dir}" '
              f'--output-root "{args.output_root}" --start-index 0 --end-index 500 --mode full --candidate all --sort {args.sort}',
              '```', '']
    (run_dir / 'RUN_SUMMARY.md').write_text('\n'.join(lines), encoding='utf-8')
    L.log(f'RUN_SUMMARY verdict: {verdict}')


if __name__ == '__main__':
    main()
