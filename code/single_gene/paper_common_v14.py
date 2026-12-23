import os,sys,json,pickle
from pathlib import Path
R=Path('/cluster3/labData/rchen/ePerturb');sys.path.insert(0,str(R/'scripts'))
import numpy as np,pandas as pd,anndata as ad
from scipy import sparse
from scipy.stats import pearsonr,spearmanr
B=R/'data/processed/benchmarks/gene_v1_4'
def load(name,seed,expression=True):
 p=B/'datasets'/name;q=np.load(p/'truth.npz',allow_pickle=True);mu=q['mean_logrna'];conditions=q['conditions'];truth={c:mu[i].astype(float) for i,c in enumerate(conditions)};roles=json.load(open(p/f'split_{seed}.json'))['roles'];degs=json.load(open(p/'degs.json'));a=ad.read_h5ad(p/'cells.h5ad') if expression else None
 return a,roles,truth,degs,q['gene_names'].astype(str)
def train_cells(a,roles):
 labels=a.obs.condition.astype(str);z=a[labels.isin(set(roles['train'])|set(roles['val']))].copy();z.obs['role']=np.where(z.obs.condition.astype(str).isin(roles['train']),'train','val');assert not (set(z.obs.condition.astype(str))&set(roles['test']));return z
def finish(name,seed,model,pred,extra=None):
 o=B/'results'/name/str(seed)/model;o.mkdir(parents=True,exist_ok=True);_,roles,t,degs,genes=load(name,seed,False);ctrl=t['ctrl'];rows=[]
 for c,p in pred.items():
  assert c in roles['test'];p=np.asarray(p,float);assert p.shape==ctrl.shape and not np.isinf(p).any();assert np.isfinite(p).all() or (extra or {}).get('partial_output');true=t[c]
  for panel in ['inclusive','nonself','all']:
   ix=np.arange(len(genes)) if panel=='all' else np.asarray(degs[c][panel],int)
   if not np.isfinite(p[ix]).all():
    rows.append(dict(dataset=name,seed=seed,model=model,condition=c,panel=panel,n_genes=len(ix),n_predicted_genes=int(np.isfinite(p[ix]).sum()),status='incomplete_gene_output',MSE=None,NormMSE=None,Pearson=None,one_minus_PCC=None,Spearman_raw=None));continue
   y=true[ix]-ctrl[ix];yh=p[ix]-ctrl[ix];mse=float(np.mean((p[ix]-true[ix])**2));base=float(np.mean(y*y));pcc=float(pearsonr(y,yh)[0]) if len(ix)>1 and np.std(y)>0 and np.std(yh)>0 else None;spearman=float(spearmanr(true[ix],p[ix])[0]) if len(ix)>1 and np.std(true[ix])>0 and np.std(p[ix])>0 else None
   rows.append(dict(dataset=name,seed=seed,model=model,condition=c,panel=panel,n_genes=len(ix),MSE=mse,NormMSE=mse/base if base>0 else None,Pearson=pcc,one_minus_PCC=1-pcc if pcc is not None else None,Spearman_raw=spearman))
 pd.DataFrame(rows).to_csv(o/'metrics.csv',index=False);np.savez_compressed(o/'predictions.npz',conditions=np.array(list(pred),dtype=str),mean_logrna=np.stack(list(pred.values())) if pred else np.zeros((0,len(genes))),gene_names=genes)
 (o/'completed.json').write_text(json.dumps(dict(status='passed' if pred else 'not_applicable',n_test=len(roles['test']),n_predictions=len(pred),coverage=len(pred)/max(len(roles['test']),1),extra=extra or {}),indent=2));print('RESULT_DONE',name,seed,model,len(pred),flush=True)
