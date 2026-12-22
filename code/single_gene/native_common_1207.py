"""Native runners: development-only RNA contract, no scoring/test-truth loader."""
import os,sys,json,pickle,hashlib
from pathlib import Path
import numpy as np,pandas as pd,anndata as ad
from scipy import sparse
R=Path('/cluster3/labData/rchen/ePerturb');sys.path.insert(0,str(R/'scripts'))
B=R/'data/processed/benchmarks/gene_1207'

def devpath(name,split_seed):return B/'datasets'/name/'development'/str(split_seed)

def load(name,split_seed,training_seed,expression=True):
 assert name in ['k562','rpe1','hepg2'] and split_seed in [120701,120702,120703] and training_seed in [1,2,3]
 p=devpath(name,split_seed);roles=json.load(open(B/'datasets'/name/f'split_{split_seed}.json'))['roles'];roles={k:list(v) for k,v in roles.items()};roles['train']=sorted(set(roles['train'])|{'ctrl'})
 q=np.load(p/'truth_development.npz',allow_pickle=True);truth={str(c):np.asarray(y,float) for c,y in zip(q['conditions'],q['mean_logrna'])}
 assert not set(truth)&set(roles['test']);assert set(roles['train'])|set(roles['val'])<=set(truth)
 degs={}
 for f in ['degs.json','degs_training.json','degs_validation.json']:
  if (p/f).exists():degs.update(json.load(open(p/f)))
 assert not set(degs)&set(roles['test'])
 a=ad.read_h5ad(p/'cells_development.h5ad') if expression else None
 if a is not None:
  assert set(a.obs.role.astype(str))<={'train','val'}
  assert not set(a.obs.condition.astype(str))&set(roles['test'])
  assert set(a.obs.loc[a.obs.condition.astype(str)=='ctrl','role'].astype(str))=={'train'}
 return a,roles,truth,degs,q['gene_names'].astype(str)

def train_cells(a,roles):
 assert not set(a.obs.condition.astype(str))&set(roles['test']);return a.copy()

def finish(name,split_seed,training_seed,model,pred,extra=None):
 _,roles,_,_,genes=load(name,split_seed,training_seed,False);assert set(pred)==set(roles['test'])
 out=B/'results'/name/str(split_seed)/str(training_seed)/model;out.mkdir(parents=True,exist_ok=True)
 values=np.stack([pred[c] for c in roles['test']]);assert values.shape==(len(roles['test']),len(genes)) and np.isfinite(values).all()
 np.savez_compressed(out/'predictions_pretest.npz',conditions=np.array(roles['test']),mean_logrna=values,gene_names=genes)
 (out/'completed.json').write_text(json.dumps(dict(status='predictions_ready_for_separate_scoring',name=name,split_seed=split_seed,training_seed=training_seed,test_RNA_in_fit=False,development_reuse=True,new_blind_test=False,extra=extra or {}),indent=2))

def locked_run(fn,model):
 import fcntl
 name,split_seed,training_seed=sys.argv[1],int(sys.argv[2]),int(sys.argv[3])
 out=B/'results'/name/str(split_seed)/str(training_seed)/model;out.mkdir(parents=True,exist_ok=True)
 with open(out/'run.lock','a') as h:
  fcntl.flock(h,fcntl.LOCK_EX);fn(name,split_seed,training_seed)
