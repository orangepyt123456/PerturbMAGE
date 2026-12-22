"""Incremental scorer for ALREADY EXPOSED development-reuse gene1207 data.

No new candidate RNA is read. Completed predictions must pass immutable hash checks
before this separate process opens historical truth. Mismatched gene order fails.
"""
import argparse
import hashlib
import html
import itertools
import importlib.util
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
from scipy.stats import rankdata

CORE = ['Agent-only', 'Post-only', 'Full', 'GEARS', 'Scouter', 'biolord']
FROZEN = ['Frozen-GenePT-Ridge','Frozen-scGPT-token-Ridge','Frozen-Geneformer-token-Ridge','Frozen-scFoundation-token-Ridge']
SPLITS = [120701, 120702, 120703]
METRICS = ['nMSE', 'MSE', 'MAE', 'deltaPearson', 'one_minus_PCC', 'Spearman', 'cosine', 'RMSratio', 'signagreement']
LABEL = 'Already-exposed historical data: development re-evaluation; NOT new independent blind confirmation.'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def loadj(path):
    return json.loads(Path(path).read_text())


def dump(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    os.replace(temp, path)


def verify_manifest(path, root, sources):
    m = loadj(path)
    if 'frozen' not in m.get('status', ''):
        raise ValueError('Invalid freeze status: ' + str(path))
    inventory = m.get('sha256', {})
    if not inventory:
        raise ValueError('Empty freeze: ' + str(path))
    source_keys = {'source_full_stack_sha256': 'full_stack_1207.py', 'source_own_runner_sha256': 'run_own_1207.py'}
    seen = set()
    for key, expected in inventory.items():
        p = sources / source_keys[key] if key in source_keys else root / key
        if not p.is_file() or sha(p) != expected:
            raise ValueError('Frozen artifact changed/missing: ' + str(p))
        seen.add(p.resolve())
    runner='run_frozen_heads_1207.py' if root.name in FROZEN else 'run_ablation_1207.py'
    if 'source_sha256' in m and sha(sources / runner) != m['source_sha256']:
        raise ValueError('Runner source changed since freeze: '+runner)
    return seen


def ready_job(job, sources, native_source_roots=None):
    """Validate completion and freeze BEFORE caller loads truth. Missing jobs return None."""
    model = job.name; seedroot = job.parent
    pred = job / 'predictions_pretest.npz'; completed = job / 'completed.json'
    if not pred.exists() or not completed.exists() or not (job / 'validation_predictions.npz').exists():
        return None
    c = loadj(completed)
    if c.get('status') != 'predictions_ready_for_separate_scoring' or c.get('test_RNA_in_fit') is not False:
        raise ValueError('Invalid completed contract: ' + str(job))
    if c.get('development_reuse') is not True or c.get('new_blind_test', False):
        raise ValueError('Missing development-reuse disclosure: ' + str(job))
    checkpoint = c.get('checkpoint') or c.get('extra', {}).get('checkpoint') or (str(job/'model.pkl') if model in FROZEN else None)
    if not checkpoint or not Path(checkpoint).exists():
        raise ValueError('Missing checkpoint: ' + str(job))
    check = Path(checkpoint)
    cpfiles = list(check.rglob('*')) if check.is_dir() else [check]
    if not any(x.is_file() for x in cpfiles):
        raise ValueError('Empty checkpoint directory: ' + str(check))
    if c.get('checkpoint_sha256') and sha(check) != c['checkpoint_sha256']:
        raise ValueError('Checkpoint hash mismatch: ' + str(check))
    if model in ['Agent-only', 'Post-only', 'Full']:
        if not (seedroot / 'main_completed.json').exists():
            return None
        freeze = seedroot / 'ownprediction_freeze.json'
        if not freeze.exists(): freeze = seedroot / 'prediction_freeze.json'
        if not freeze.exists(): return None
        seen = verify_manifest(freeze, seedroot, sources)
        if pred.resolve() not in seen or check.resolve() not in seen:
            raise ValueError('Prediction/checkpoint absent from own freeze')
    elif model not in ['GEARS', 'Scouter', 'biolord']:
        freeze = job / 'prediction_freeze.json'
        if not freeze.exists(): return None
        seen = verify_manifest(freeze, job, sources)
        if pred.resolve() not in seen or check.resolve() not in seen:
            raise ValueError('Prediction/checkpoint absent from ablation freeze')
    elif model == 'GEARS' and not (job / 'blind_predictions_completed.json').exists():
        return None
    if model == 'GEARS':
        gears_done = loadj(job / 'blind_predictions_completed.json')
        if gears_done.get('status') != 'passed' or sha(check) != gears_done.get('checkpoint_sha256'):
            raise ValueError('GEARS completion checkpoint hash mismatch')
    # Native jobs do not originally create a freeze: establish immutable inventory
    # after completed predictions, before opening historical truth. Include every
    # checkpoint file recursively, source, predictions, completion and configuration.
    excluded = {'run.lock', 'before_score_inventory.json', 'native_source_supplement.json'}
    files = [p for p in job.rglob('*') if p.is_file() and p.name not in excluded]
    if model in ['Agent-only', 'Post-only', 'Full']:
        source_names = ['run_own_1207.py', 'full_stack_1207.py']
    elif model in ['GEARS', 'Scouter', 'biolord']:
        source_names = ['run_' + model.lower() + '_1207.py', 'native_common_1207.py']
    elif model in FROZEN:
        source_names = ['run_frozen_heads_1207.py', 'full_stack_1207.py']
    else:
        source_names = ['run_ablation_1207.py', 'full_stack_1207.py']
    files += [sources / n for n in source_names if (sources / n).exists()]
    native_files=[]
    if model in ['GEARS', 'Scouter', 'biolord']:
        native_roots=list((native_source_roots or {}).get(model, []))
        try:
            spec=importlib.util.find_spec(model.lower())
            if spec and spec.submodule_search_locations:
                native_roots += [Path(p) for p in spec.submodule_search_locations]
        except (ImportError,ValueError,AttributeError):
            pass
        for native_root in native_roots:
            if not native_root.is_dir(): raise ValueError('Missing declared native source root: '+str(native_root))
            native_files += [p for p in native_root.rglob('*.py') if '.git' not in p.parts]
        if not native_roots:
            raise ValueError('Native model source not found in scorer environment; supply --native-source-root '+model+'=/absolute/package/source')
    files += [p for p in cpfiles if p.is_file()]
    files += [sources / 'native_exact_speed_v13.py'] if (sources / 'native_exact_speed_v13.py').exists() else []
    inventory = {str(p.resolve()): sha(p) for p in sorted(set(files))}
    frozen = job / 'before_score_inventory.json'
    if frozen.exists():
        if loadj(frozen)['sha256'] != inventory:
            raise ValueError('Completed job changed after first scoring inventory: ' + str(job))
    else:
        dump(frozen, {'status': 'frozen_before_historical_truth_scoring', 'development_reuse': True, 'new_blind_test': False, 'sha256': inventory})
    # Separate native package source inventory keeps earlier base inventories valid.
    # Existing earlier scores are historical development scores; never mislabel a
    # newly added source audit as preceding those earlier scoring events.
    if native_files:
        extra=job/'native_source_supplement.json'; hashes={str(p.resolve()):sha(p) for p in sorted(set(native_files))}
        if extra.exists():
            if loadj(extra)['sha256']!=hashes: raise ValueError('Native source package changed after source audit')
        else: dump(extra,dict(status='source_inventory_before_this_scoring',prior_historical_scores_may_exist=True,sha256=hashes))
    return sha(frozen)


def pearson(a, b):
    a = a - a.mean(); b = b - b.mean()
    den = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.dot(a, b) / den) if len(a) >= 2 and den > 0 else np.nan


def metric(y, p):
    n = len(y)
    if not n:
        return {**dict.fromkeys(METRICS, np.nan), 'n_genes': 0, 'signagreement_count': 0, 'low_effect_count': 0}
    mse = float(np.mean((p-y)**2)); denom = float(np.mean(y*y))
    pc = pearson(p, y); norm = np.linalg.norm(p) * np.linalg.norm(y)
    signs = np.abs(y) >= .1
    return dict(nMSE=mse/denom if denom > 0 else np.nan, MSE=mse,
        MAE=float(np.mean(np.abs(p-y))), deltaPearson=pc, one_minus_PCC=1-pc,
        Spearman=pearson(rankdata(p), rankdata(y)), cosine=float(p@y/norm) if norm > 0 else np.nan,
        RMSratio=float(np.sqrt(np.mean(p*p)/denom)) if denom > 0 else np.nan,
        signagreement=float(np.mean(np.sign(p[signs]) == np.sign(y[signs]))) if signs.any() else np.nan,
        signagreement_count=int(signs.sum()), low_effect_count=int((~signs).sum()), n_genes=n)


def score_job(job, dataset, fingerprint, cache):
    csv = cache / 'metrics.csv'; meta = cache / 'cache.json'
    # Historical truth/panel hashes included in cache identity, never silently mix versions.
    truthfiles = ['truth_all.npz', 'degs_all.json', 'control_mean.npy', 'gene_metadata.json', f'split_{job.parent.parent.name}.json']
    sourcehash = {x: sha(dataset/x) for x in truthfiles}
    key = {'job_freeze': fingerprint, 'scorer_sha256': sha(__file__), 'source': sourcehash}
    if csv.exists() and meta.exists() and loadj(meta) == key:
        return pd.read_csv(csv)
    q = np.load(dataset/'truth_all.npz', allow_pickle=False)
    genes = q['gene_names'].astype(str).tolist(); cond = q['conditions'].astype(str).tolist()
    metadata=loadj(dataset/'gene_metadata.json')
    if len(set(cond)) != len(cond): raise ValueError('Duplicated truth condition identifiers')
    if 'gene_ids' in q.files:
        gene_ids=q['gene_ids'].astype(str).tolist()
        if len(gene_ids)!=len(genes) or len(set(gene_ids))!=len(gene_ids): raise ValueError('Duplicated or invalid truth gene IDs; do not deduplicate outputs')
        if gene_ids!=metadata.get('gene_ids'): raise ValueError('Truth gene ID order differs from metadata')
    elif len(set(genes)) != len(genes):
        raise ValueError('Duplicate display gene symbols without unique underlying gene IDs')
    if genes != metadata['gene_names']:
        raise ValueError('Truth gene order differs from metadata')
    control = np.load(dataset/'control_mean.npy'); truth = dict(zip(cond, q['mean_logrna']))
    if control.shape != (len(genes),) or not np.isfinite(control).all(): raise ValueError('Bad control')
    np.testing.assert_allclose(control, truth['ctrl'], rtol=0, atol=0)
    r = loadj(dataset/f'split_{job.parent.parent.name}.json'); expected = r['roles']['test']
    pred = np.load(job/'predictions_pretest.npz', allow_pickle=False)
    if pred['gene_names'].astype(str).tolist() != genes:
        raise ValueError('FAIL: prediction gene order does not exactly match truth: ' + str(job))
    if 'gene_ids' in pred.files and pred['gene_ids'].astype(str).tolist()!=metadata.get('gene_ids'):
        raise ValueError('FAIL: prediction gene ID order does not match truth')
    pc = pred['conditions'].astype(str).tolist(); values = pred['mean_logrna']
    if len(set(pc)) != len(pc) or not set(pc)<=set(expected): raise ValueError('Extra/duplicate prediction conditions')
    training_total=len(r['roles'].get('train',[])); training_represented=training_total
    if job.name in FROZEN:
        coverage=loadj(job/'coverage.json'); unsupported={x['condition'] for x in coverage['unsupported']}
        covered=set(expected)-unsupported
        if set(pc)!=covered or coverage['by_role']['test']['total']!=len(expected) or coverage['by_role']['test']['represented']!=len(pc):
            raise ValueError('Frozen-head predictions do not match explicit vocabulary coverage')
        training_total=coverage['by_role']['train']['total']; training_represented=coverage['by_role']['train']['represented']
    elif job.name == 'Scouter' and (job/'repair_protocol.json').exists():
        coverage=loadj(job/'coverage.json')
        missing=set(coverage.get('missing_conditions',{}).get('test',[]))
        if set(pc) != set(expected)-missing:
            raise ValueError('Scouter repaired predictions do not match its explicit vocabulary coverage')
        training_total=len(r['roles'].get('train',[]))
        training_represented=training_total-len(coverage.get('missing_conditions',{}).get('train',[]))
    elif set(pc)!=set(expected): raise ValueError('Incomplete prediction conditions')
    if values.shape != (len(pc), len(genes)) or not np.isfinite(values).all(): raise ValueError('Invalid prediction matrix')
    degs = loadj(dataset/'degs_all.json'); rows = []
    for c, value in zip(pc, values):
        dy = np.asarray(truth[c], float)-control; dp = np.asarray(value, float)-control
        for panel, indices in [('DE20_nonself', degs[c]['nonself']), ('DE20_inclusive', degs[c]['inclusive']), ('all', list(range(len(genes))))]:
            ix = np.asarray(indices, dtype=int)
            if ix.ndim != 1 or (ix < 0).any() or (ix >= len(genes)).any() or len(set(ix.tolist())) != len(ix):
                raise ValueError('Invalid DEG gene indices: ' + c)
            rows.append(dict(dataset=dataset.name, split_seed=int(job.parent.parent.name), training_seed=int(job.parent.name),
                model=job.name, condition=c, panel=panel, expected_targets=len(expected), development_reuse=True,
                new_blind_test=False,training_total_targets=training_total,training_represented_targets=training_represented,
                **metric(dy[ix], dp[ix])))
    frame = pd.DataFrame(rows); cache.mkdir(parents=True, exist_ok=True); frame.to_csv(csv, index=False); dump(meta, key)
    return frame


def summarize(frame):
    output = []
    for keys, group in frame.groupby(['dataset','split_seed','training_seed','model','panel'], sort=True):
        row = dict(zip(['dataset','split_seed','training_seed','model','panel'], keys))
        row.update(n_targets=len(group), expected_targets=int(group.expected_targets.iloc[0]), coverage=len(group)/int(group.expected_targets.iloc[0]))
        row.update(training_total_targets=int(group.training_total_targets.iloc[0]),training_represented_targets=int(group.training_represented_targets.iloc[0]))
        for name in METRICS:
            row[name+'_mean'] = group[name].mean(); row[name+'_median'] = group[name].median(); row[name+'_valid_n'] = int(group[name].notna().sum())
        row['signagreement_count'] = int(group.signagreement_count.sum())
        row['low_effect_count'] = int(group.low_effect_count.sum()); output.append(row)
    return pd.DataFrame(output)


def permutation_error_means(frame):
    """Average 20 independently scored errors, never average predictions first."""
    derived=[]
    for prefix,label in [('Agent-graph-identity-shuffle-','Graph-identity-permutation-error-mean'),
                         ('Agent-query-label-shuffle-','Query-label-permutation-error-mean')]:
        subset=frame[frame.model.str.startswith(prefix)]
        if subset.empty: continue
        keys=['dataset','split_seed','training_seed','condition','panel']
        for _,g in subset.groupby(keys,sort=False):
            if g.model.nunique()!=20: continue
            row=g.iloc[0].to_dict(); row['model']=label
            for metricname in METRICS: row[metricname]=g[metricname].mean()
            row['aggregation']='mean of 20 separately scored permutation errors; not a trained model'
            derived.append(row)
    if derived: return pd.concat([frame,pd.DataFrame(derived)],ignore_index=True)
    return frame


def paired(frame, nboot):
    # Each split has a separate CI; repeated targets across splits are never pooled.
    a = frame[frame.panel == 'DE20_nonself'].groupby(['dataset','split_seed','model','condition'], as_index=False).agg(nMSE=('nMSE','mean'), n_seeds=('training_seed','nunique'))
    rows = []
    for (dataset, split), g in a.groupby(['dataset','split_seed']):
        models = sorted(g.model.unique()); pivot = g.pivot(index='condition', columns='model', values='nMSE')
        counts = g.pivot(index='condition', columns='model', values='n_seeds')
        for model in models:
            refs = ['GEARS','Scouter','biolord','Agent-only','Post-only'] if model in CORE+FROZEN else ['Full' if model.startswith('Full-') else 'Agent-only']
            for ref in refs:
                if ref == model or ref not in models: continue
                complete = (counts[model] == 3) & (counts[ref] == 3)
                d = (pivot[model]-pivot[ref])[complete].dropna().to_numpy()
                if not len(d): continue
                seed = int.from_bytes(hashlib.sha256(f'{dataset}/{split}/{model}/{ref}'.encode()).digest()[:4], 'little')
                rng = np.random.default_rng(seed); boots = np.empty(nboot)
                for start in range(0, nboot, 250):
                    end = min(start+250,nboot); boots[start:end] = d[rng.integers(0,len(d),size=(end-start,len(d)))].mean(1)
                rows.append(dict(dataset=dataset, split_seed=split, model=model, reference=ref, panel='DE20_nonself', metric='nMSE',
                    n_targets=len(d), training_seeds_per_target=3, paired_mean_delta=float(d.mean()), median_delta=float(np.median(d)),
                    ci_low=float(np.quantile(boots,.025)), ci_high=float(np.quantile(boots,.975)), bootstrap_samples=nboot,
                    training_support_may_differ=model in FROZEN or ref in FROZEN,
                    aggregation='training seeds averaged within target; one split only; negative favors model'))
    return pd.DataFrame(rows)


def render(report, summary, pairs, status):
    primary = summary[summary.panel == 'DE20_nonself'] if len(summary) else pd.DataFrame()
    if len(primary):
        percell = primary.groupby(['dataset','model'])[['nMSE_mean','MSE_mean','deltaPearson_mean','coverage']].mean().reset_index()
        macro = percell.groupby('model').agg(nMSE=('nMSE_mean','mean'), deltaPearson=('deltaPearson_mean','mean'), backgrounds=('dataset','nunique')).sort_values('nMSE').reset_index()
        macro['evidence'] = 'partial unless 3 backgrounds ×3 splits ×3 seeds complete; see status'
        table = percell.to_html(index=False, float_format=lambda x:f'{x:.4f}') + '<h2>Equal-background macro average (provisional while incomplete)</h2>' + macro.to_html(index=False, float_format=lambda x:f'{x:.4f}')
        percell.to_csv(report/'per_background.csv',index=False); macro.to_csv(report/'macro_average.csv',index=False)
    else: table = '<p>No completed, hash-verified jobs yet.</p>'
    across = pd.DataFrame()
    if len(pairs):
        across = pairs.groupby(['dataset','model','reference'],as_index=False).agg(split_count=('split_seed','nunique'), mean_split_delta=('paired_mean_delta','mean'), min_split_delta=('paired_mean_delta','min'), max_split_delta=('paired_mean_delta','max'))
        across.to_csv(report/'paired_across_splits.csv',index=False)
    content = '<!doctype html><meta charset="utf-8"><title>ePerturb gene 1207</title><style>body{font:15px system-ui;margin:32px;max-width:1400px} .banner{background:#fff0c2;padding:20px;border:2px solid #b56d00}table{border-collapse:collapse;font-size:13px}td,th{padding:6px;border:1px solid #ddd}h2{margin-top:30px}</style>'
    content += '<h1>ePerturb gene 1207</h1><div class="banner"><b>' + html.escape(status['status']) + '</b><br>' + LABEL + '<br>Ready core jobs: ' + str(status['core_ready']) + '/162. Incomplete models and unpaired seeds must not be interpreted as a final ranking.</div>'
    content += '<p>Primary: per-target DE20 nonself nMSE; lower is better. Predeclared sign threshold |true delta| ≥0.1; eligible and low-effect counts appear in CSVs. Zero-denominator nMSE and constant Pearson are NA. Every prediction has exact gene-order validation. No repeated-target cross-split pooled CI. Full channel-removal refits are optional; extension-model feasibility/completion is tracked separately.</p><h2>Primary results by background</h2>' + table
    content += '<p>Gene-ID uniqueness is verified against the frozen input panel. Repeated display symbols are retained. Older prediction archives carry ordered symbols without gene IDs; a swap confined to two identical symbol labels cannot be detected from labels alone. No output dimension is dropped.</p>'
    if status.get('frozen_head_coverage'):
        content += '<h2>Frozen representations + supervised RNA heads (not zero-shot)</h2><p>Missing-vocabulary targets are omitted, never zero-filled. Training target coverage can differ. Paired comparisons use only common covered test targets.</p>'
        content += '<p>All four heads are locally supervised Ridge predictors, not the native perturbation performance of released foundation models. GenePT uses published text-gene vectors. scGPT uses GeneEncoder.enc_norm applied to static token rows (512D); Geneformer uses static token rows (256D). The job labelled Frozen-scFoundation-token-Ridge uses genemap-indexed pos_emb rows: a static gene-position table (768D), not scFoundation full-encoder or contextual-cell representations. Existing job labels/checkpoints are preserved.</p>'
        content += pd.DataFrame(status['frozen_head_coverage']).to_html(index=False)
    capability=status.get('model_capability',[])
    if capability:
        content += '<h2>Extended models: capability and NA reasons</h2>'
        columns=['name','status','interface','gate']
        content += pd.DataFrame(capability).reindex(columns=columns).fillna('').to_html(index=False,escape=True)
    if len(across): content += '<h2>Split-specific paired deltas summarized descriptively</h2>' + across.to_html(index=False,float_format=lambda x:f'{x:.4f}')
    content += '<p>Full tables: <a href="metrics.csv">per target</a> · <a href="summary.csv">all panels/metrics</a> · <a href="paired.csv">paired bootstrap by split</a> · <a href="status.json">job completeness and errors</a></p>'
    (report/'index.html').write_text(content,encoding='utf-8')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project-root',default='/cluster3/labData/rchen/ePerturb')
    parser.add_argument('--benchmark-root'); parser.add_argument('--report-root'); parser.add_argument('--source-dir')
    parser.add_argument('--bootstrap',type=int,default=5000)
    parser.add_argument('--native-source-root',action='append',default=[],metavar='MODEL=PATH',help='Additional native source directory to recursively hash; repeat as needed')
    parser.add_argument('--capability-file',help='Machine-readable baseline capability audit to include in HTML')
    args=parser.parse_args(); root=Path(args.project_root)
    bench=Path(args.benchmark_root) if args.benchmark_root else root/'data/processed/benchmarks/gene_1207'
    report=Path(args.report_root) if args.report_root else root/'reports/gene_1207'
    sources=Path(args.source_dir) if args.source_dir else root/'scripts'
    native_source_roots={}
    for item in args.native_source_root:
        model,path=item.split('=',1); native_source_roots.setdefault(model,[]).append(Path(path))
    report.mkdir(parents=True,exist_ok=True); ready=[]; errors=[]; missing=[]; ablation=[]
    # All readiness checks and before-score inventories happen before any truth load.
    for ds,split,seed in itertools.product(['k562','rpe1','hepg2'],SPLITS,[1,2,3]):
        run=bench/'results'/ds/str(split)/str(seed)
        ready_names=set()
        for model in sorted(set(CORE)|{p.name for p in run.iterdir() if p.is_dir()} if run.exists() else set(CORE)):
            job=run/model
            try:
                finger=ready_job(job,sources,native_source_roots)
                if finger:
                    ready.append((job,bench/'datasets'/ds,finger)); ready_names.add(model)
                elif model in CORE: missing.append(str(job.relative_to(bench)))
            except Exception as exc: errors.append({'job':str(job),'error':str(exc)})
        feature_source=bench/'datasets'/ds/'feature_source.json'
        channels=loadj(feature_source)['active_channels'] if feature_source.exists() else []
        groups=[g for g in ['ppi','pathway','tf','grn','fm','lit'] if any(c.startswith(g+'_') for c in channels)]
        expected_ablations=['No-change','Fixed-50-50','Train-mean','Agent-uniform','Agent-single-selected','No-graph']
        expected_ablations += ['Agent-single-'+c for c in channels]+['Agent-without-channel-'+c for c in channels]+['Agent-without-group-'+g for g in groups]
        expected_ablations += [f'Agent-query-label-shuffle-{j:02d}' for j in range(20)]+[f'Agent-graph-identity-shuffle-{j:02d}' for j in range(20)]
        ablation.append({'dataset':ds,'split_seed':split,'training_seed':seed,
            'agent_ablation_complete':(run/'ablation_completed.json').exists(),
            'missing_agent_ablation_predictions':sorted(set(expected_ablations)-ready_names),
            'full_ablation_complete':(run/'ablation_full_completed.json').exists()})
    frames=[]
    for job,data,finger in ready:
        try: frames.append(score_job(job,data,finger,report/'_jobs'/job.relative_to(bench/'results')))
        except Exception as exc: errors.append({'job':str(job),'error':str(exc)})
    frame=pd.concat(frames,ignore_index=True) if frames else pd.DataFrame()
    if len(frame):
        frame=permutation_error_means(frame)
        frame.to_csv(report/'metrics.csv',index=False); summary=summarize(frame); pairs=paired(frame,args.bootstrap)
    else: summary=pd.DataFrame(); pairs=pd.DataFrame(); frame.to_csv(report/'metrics.csv',index=False)
    summary.to_csv(report/'summary.csv',index=False); pairs.to_csv(report/'paired.csv',index=False)
    core_ready=sum(job.name in CORE for job,_,_ in ready)
    coverage_rows=[]
    for job,_,_ in ready:
        if job.name not in FROZEN: continue
        coverage=loadj(job/'coverage.json')
        row=dict(dataset=job.parent.parent.parent.name,split_seed=int(job.parent.parent.name),training_seed=int(job.parent.name),model=job.name)
        for role in ['train','val','test']:
            row[role+'_total']=coverage['by_role'][role]['total']; row[role+'_represented']=coverage['by_role'][role]['represented']
        coverage_rows.append(row)
    pd.DataFrame(coverage_rows).to_csv(report/'frozen_head_coverage.csv',index=False)
    capability_path=Path(args.capability_file) if args.capability_file else sources/'baseline_capability_1207.json'
    capability=loadj(capability_path).get('models',[]) if capability_path.exists() else []
    status=dict(status='RUNNING / INCOMPLETE',development_reuse=True,new_blind_test=False,source_statement=LABEL,
        updated_unix=time.time(),core_ready=core_ready,core_expected=162,scored_jobs=len(frames),missing_core_jobs=missing,
        errors=errors,ablation=ablation,bootstrap=args.bootstrap,signagreement_true_delta_threshold=.1,
        full_channel_ablation_required=False,extension_models={'PerturbNet':'not included in core-completion declaration; see separate capability/run status','frozen_foundation_models':'not included in core-completion declaration; see separate capability/run status'},
        frozen_head_coverage=coverage_rows,model_capability=capability,
        frozen_representation_extraction={'GenePT':'Published text-gene vectors + locally supervised Ridge','scGPT':'GeneEncoder.enc_norm(token rows), static 512D + locally supervised Ridge','Geneformer':'Static token rows, 256D + locally supervised Ridge','scFoundation':'genemap-indexed pos_emb static gene-position table, 768D + locally supervised Ridge; NOT full encoder/contextual representation'},
        uncertainty='Per-split target bootstrap after three training seeds averaged; cross-split differences descriptive only.')
    if core_ready==162 and all(x['agent_ablation_complete'] and not x['missing_agent_ablation_predictions'] for x in ablation) and not errors:
        status['status']='CORE COMPLETE (six models + Agent channel ablations); development re-evaluation; extensions tracked separately'
    dump(report/'status.json',status); render(report,summary,pairs,status)
    print(json.dumps({'status':status['status'],'core_ready':core_ready,'scored_jobs':len(frames),'errors':errors,'report':str(report)},ensure_ascii=False))
    return 1 if errors else 0


if __name__=='__main__': sys.exit(main())
