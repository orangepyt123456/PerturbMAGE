"""Development reuse of three historically exposed cohorts; never a blind-data claim."""
import json,sys,hashlib
from pathlib import Path
import numpy as np
R=Path('/cluster3/labData/rchen/ePerturb');sys.path.insert(0,str(R/'scripts'))
from run_eperturb_paper_v14 import ensg
from gene_system_v12 import GI
B=R/'data/processed/benchmarks/gene_1207'
SOURCE={'k562':'replogle_k562_essential','rpe1':'replogle_rpe1_essential','hepg2':'hepg2'}
def dump(p,d):p.write_text(json.dumps(d,indent=2))
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def prepare(name):
 source=SOURCE[name];old=R/'data/processed/benchmarks'/('gene_v1_6/independent_benchmark' if name=='hepg2' else 'gene_v1_4')/'datasets'/source
 out=B/'datasets'/name;out.mkdir(parents=True,exist_ok=True)
 if (out/'completed.json').exists():return
 paths=[old/'truth_development.npz',old/'truth_test.npz'] if name=='hepg2' else [old/'truth.npz']
 truth={};genes=None;geneids=None
 for p in paths:
  q=np.load(p,allow_pickle=True);gg=q['gene_names'].astype(str);ii=q['gene_ids'].astype(str) if 'gene_ids' in q.files else gg
  if genes is None:genes=gg;geneids=ii
  else:assert gg.tolist()==genes.tolist()
  for c,y in zip(q['conditions'].astype(str),q['mean_logrna']):
   if c in truth:np.testing.assert_allclose(truth[c],y,rtol=1e-6,atol=1e-6)
   truth[c]=np.asarray(y,np.float32)
 degs={}
 dp=[old/'degs.json']
 if name=='hepg2':
  testdeg=next((old/n for n in ['degs_test.json','test_degs.json'] if (old/n).exists()),None)
  assert testdeg is not None,'Need actual HepG2 test DEG path';dp.append(testdeg)
 for p in dp:degs.update(json.load(open(p)))
 feature=old if name=='hepg2' else R/'data/processed/benchmarks/gene_v1_5/features'/source
 ready=json.load(open(feature/'graph_features/ready.json' if name=='hepg2' else feature/'ready.json'))
 feature=feature/'graph_features' if name=='hepg2' else feature
 xf=json.load(open(old/'Full_X.conditions.json'));X=np.load(old/'Full_X.npy');xp={c:i for i,c in enumerate(xf)};kp={c:i for i,c in enumerate(ready['conditions'])}
 keep=[];excluded=[];seen=set()
 for c in sorted(truth):
  if c=='ctrl':continue
  ids=[ensg(g) for g in c.split('+') if g!='ctrl'];key=tuple(sorted(g for g in ids if g is not None))
  reason=None
  if len(ids)!=1 or not all(g in GI for g in ids):reason='not_unique_prior_single_target'
  elif c not in xp or c not in kp or c not in degs:reason='missing_frozen_feature_or_DEG'
  elif key in seen:reason='duplicate_canonical_target'
  if reason:excluded.append(dict(condition=c,reason=reason));continue
  seen.add(key);keep.append(c)
 assert len(keep)>=50
 ix=[xp[c] for c in keep];XX=X[ix].copy();XX[:,:128]=0;np.save(out/'Xpost.npy',XX);np.save(out/'kernel_rows.npy',np.array([kp[c] for c in keep]))
 np.savez_compressed(out/'truth_all.npz',conditions=np.array(['ctrl']+keep),mean_logrna=np.stack([truth[c] for c in ['ctrl']+keep]),gene_names=genes,gene_ids=geneids)
 dump(out/'degs_all.json',{c:degs[c] for c in keep});dump(out/'conditions.json',keep);dump(out/'gene_metadata.json',dict(gene_names=genes.tolist(),gene_ids=geneids.tolist()));np.save(out/'control_mean.npy',truth['ctrl'])
 dump(out/'feature_source.json',dict(path=str(feature),active_channels=ready['active_channels'],historical_panel_and_priors=True))
 for seed in [120701,120702,120703]:
  order=np.random.default_rng(seed).permutation(len(keep));nt=int(.20*len(keep));nv=int(.16*len(keep));te=order[:nt];va=order[nt:nt+nv];tr=order[nt+nv:];Y=np.full((len(keep),len(genes)),np.nan,np.float32)
  for i in tr:Y[i]=truth[keep[i]]-truth['ctrl']
  np.save(out/f'Y_training_{seed}.npy',Y);dump(out/f'panels_training_{seed}.json',{str(int(i)):degs[keep[i]]['nonself'] for i in tr})
  dump(out/f'split_{seed}.json',dict(seed=seed,train_idx=tr.tolist(),val_idx=va.tolist(),test_idx=te.tolist(),roles={r:[keep[i] for i in a] for r,a in [('train',tr),('val',va),('test',te)]},split_unit='canonical single target',development_reuse=True,new_blind_test=False))
 original=json.load(open(old/'completed.json')) if (old/'completed.json').exists() else {};hashes={str(p):sha(p) for p in paths+dp+[old/'Full_X.npy',old/'Full_X.conditions.json']}
 dump(out/'source.json',dict(name=name,source=str(old),source_truth=[str(p) for p in paths],source_artifact_sha256=hashes,original_source_sha256=original.get('source_sha256'),n_targets=len(keep),excluded=excluded,panel='Frozen historical source panel, NOT recomputed for each new split; data already exposed. Strict nested fitting does not imply fresh data or panel independence.',source_cells=str(old/('cells_development.h5ad' if name=='hepg2' else 'cells.h5ad'))))
 dump(out/'completed.json',dict(status='passed',n_targets=len(keep),n_genes=len(genes),development_reuse=True));print('PREPARED_1207',name,len(keep),flush=True)
if __name__=='__main__':
 for name in sys.argv[1:] or SOURCE:prepare(name)
