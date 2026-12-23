"""Algebraically identical grouped losses; native model/trainer remain unchanged."""
import sys,json,importlib
from pathlib import Path
import numpy as np,torch
_cache={}

def _weights(pred,group,nonzero,control_all=False):
 key=(id(nonzero),str(pred.device),str(pred.dtype),pred.shape[1],control_all)
 if key not in _cache:
  names=sorted(set(nonzero)|({'ctrl'} if control_all else set()));lookup={g:i for i,g in enumerate(names)};mask=np.zeros((len(names),pred.shape[1]),np.float64)
  for i,g in enumerate(names):
   ix=np.arange(pred.shape[1]) if g=='ctrl' and control_all else np.asarray(nonzero[g],int)
   if not len(ix):raise ValueError('empty native training loss mask')
   mask[i,ix]=1./len(ix)
  _cache[key]=(lookup,torch.as_tensor(mask,dtype=pred.dtype,device=pred.device))
 lookup,masks=_cache[key];group=np.asarray(group);unique,inverse,counts=np.unique(group,return_inverse=True,return_counts=True);idx=torch.tensor([lookup[g] for g in group],device=pred.device);den=torch.as_tensor(counts[inverse]*len(unique),dtype=pred.dtype,device=pred.device)
 return masks[idx]/den[:,None]

def scouter_loss(pred_expr,true_expr,ctrl_expr,group,nonzero_idx_dict,gamma,lambda_):
 weights=_weights(pred_expr,group,nonzero_idx_dict);loss=(true_expr-pred_expr).abs()**(2+gamma)+lambda_*(torch.sign(true_expr-ctrl_expr)-torch.sign(pred_expr-ctrl_expr))**2
 return (loss*weights).sum()

def gears_loss(pred,y,perts,ctrl=None,direction_lambda=1e-3,dict_filter=None):
 weights=_weights(pred,perts,dict_filter,True);loss=(pred-y)**4+direction_lambda*(torch.sign(y-ctrl)-torch.sign(pred-ctrl))**2
 return (loss*weights).sum()

def gears_metrics(results):
 # Same per-perturbation rows in the same order as np.where, indexed once.
 from sklearn.metrics import mean_squared_error
 from scipy.stats import pearsonr
 groups={}
 for i,p in enumerate(results['pert_cat']):groups.setdefault(p,[]).append(i)
 metrics={k:[] for k in ['mse','pearson','mse_de','pearson_de']};per={}
 for p in sorted(groups):
  ix=groups[p];per[p]={}
  for suffix,pkey,ykey in [('', 'pred','truth'),('_de','pred_de','truth_de')]:
   if p=='ctrl' and suffix:
    per[p].update(mse_de=0,pearson_de=0);continue
   a=results[pkey][ix].mean(0);b=results[ykey][ix].mean(0);r=pearsonr(a,b)[0];r=0 if np.isnan(r) else r;v=mean_squared_error(a,b)
   for k,x in [('mse'+suffix,v),('pearson'+suffix,r)]:per[p][k]=x;metrics[k].append(x)
 return {k:np.mean(v) for k,v in metrics.items()},per

def verify_and_install(kind,out):
 """Checks random tensors only, including repeated conditions and unequal masks."""
 module=importlib.import_module('scouter.Scouter' if kind=='Scouter' else 'gears.gears');native=module.gears_loss if kind=='Scouter' else module.loss_fct;fast=scouter_loss if kind=='Scouter' else gears_loss;checks=[]
 devices=['cpu']+(['cuda:0'] if torch.cuda.is_available() else [])
 for device in devices:
  for dtype in [torch.float64,torch.float32]:
   rng=np.random.default_rng(72);group=np.array(['a','b','a','c','d','b','c','a','d','a','b','d'],dtype=object)
   if kind=='GEARS':group[1]='ctrl'
   nz={g:np.sort(rng.choice(37,n,replace=False)) for g,n in [('a',3),('b',17),('c',31),('d',37)]};p=torch.tensor(rng.normal(size=(12,37)),dtype=dtype,device=device,requires_grad=True);y=torch.tensor(rng.normal(size=(12,37)),dtype=dtype,device=device);ctrl=torch.tensor(rng.normal(size=(12,37) if kind=='Scouter' else (37,)),dtype=dtype,device=device)
   if kind=='Scouter':args=(p,y,ctrl,group,nz,0.,.5)
   else:args=(p,y,group,ctrl,.1,nz)
   a=native(*args);ga=torch.autograd.grad(a,p,retain_graph=True)[0];b=fast(*args);gb=torch.autograd.grad(b,p)[0];tol=1e-10 if dtype==torch.float64 else 3e-5;loss_tol=3e-5 if a.dtype==torch.float32 else tol;torch.testing.assert_close(a.double(),b.double(),rtol=loss_tol,atol=loss_tol);torch.testing.assert_close(ga,gb,rtol=tol,atol=tol);checks.append(dict(device=device,dtype=str(dtype),native_loss_dtype=str(a.dtype),loss_abs_difference=float(abs(a-b)),max_abs_gradient_difference=float((ga-gb).abs().max())))
 if kind=='GEARS':
  rng=np.random.default_rng(99);r=dict(pert_cat=np.array(['b','a','ctrl','b','d','a','d','c','c','a']),pred=rng.normal(size=(10,37)),truth=rng.normal(size=(10,37)),pred_de=rng.normal(size=(10,20)),truth_de=rng.normal(size=(10,20)));a,ap=module.compute_metrics(r);b,bp=gears_metrics(r)
  for k in a:np.testing.assert_allclose(a[k],b[k],rtol=1e-12,atol=1e-12)
  for p in ap:
   for k in ap[p]:np.testing.assert_allclose(ap[p][k],bp[p][k],rtol=1e-12,atol=1e-12)
  module.compute_metrics=gears_metrics;module.loss_fct=fast
 else:module.gears_loss=fast
 _cache.clear();q=dict(status='passed',model=kind,checks=checks,real_holdout_values_used=False,model_architecture_changed=False,objective_changed=False,optimizer_or_epoch_budget_changed=False,metrics_index_equivalence=(kind=='GEARS'));Path(out).write_text(json.dumps(q,indent=2));print('NATIVE_EXACT_SPEEDUP_VERIFIED',kind,flush=True)
