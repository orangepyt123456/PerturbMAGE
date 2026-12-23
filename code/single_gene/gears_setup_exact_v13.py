"""Avoid launching parallel Numba kernels for every tiny perturbation group."""
import json,inspect
import numpy as np
from scipy import sparse
def stats(x,axis=0):
 if axis!=0:raise ValueError('Only native gene statistics axis is supported')
 if not sparse.isspmatrix_csr(x):x=sparse.csr_matrix(x)
 x=x.copy();x.sum_duplicates();n=x.shape[0];d=x.data.astype(np.float64);mean=np.bincount(x.indices,weights=d,minlength=x.shape[1])/n;var=np.bincount(x.indices,weights=d*d,minlength=x.shape[1])/n-mean**2
 if n!=1:var*=n/(n-1)
 return mean,var
def install(out):
 import scanpy.tools._rank_genes_groups as m
 original=m._get_mean_var;rng=np.random.default_rng(20261130);checks=[]
 for n in [2,16,128]:
  x=sparse.csr_matrix(rng.poisson(.8,(n,2000)).astype(np.float32));a,b=original(x);c,d=stats(x);np.testing.assert_allclose(a,c,rtol=1e-12,atol=1e-12);np.testing.assert_allclose(b,d,rtol=1e-12,atol=1e-12);checks.append(dict(n=n,max_mean_error=float(abs(a-c).max()),max_variance_error=float(abs(b-d).max())))
 # Native Scanpy still performs the Welch test, BH correction, sorting and
 # all condition processing. Only sparse sums used for means/variances change.
 m._get_mean_var=stats
 out.write_text(json.dumps(dict(status='passed',checks=checks,test_response_used=False,change='Float64 CSR sums replacing per-group Numba thread launches; native Scanpy tests and gene ranking retained'),indent=2))

def first20(top,allowed):
 allowed=set(allowed);result=[]
 for i in top:
  if i in allowed:
   result.append(i)
   if len(result)==20:break
 return result

def dropout(out):
 import gears.data_utils as module
 import anndata as ad,pandas as pd
 original=module.get_dropout_non_zero_genes;source=inspect.getsource(original)
 source=source.replace('[i for i in gene_idx_top if i in non_dropouts][:20]','_first20_exact(gene_idx_top, non_dropouts)').replace('[i for i in gene_idx_top if i in non_zero][:20]','_first20_exact(gene_idx_top, non_zero)')
 source=source.replace('X = np.mean(adata[adata.obs.condition == p].X, axis = 0)','X = condition2mean_expression[p]')
 assert 'adata[adata.obs.condition == p].X' not in source
 assert '_first20_exact(gene_idx_top, non_zero)' in source
 scope=dict(module.__dict__);scope['_first20_exact']=first20;exec(compile(source,'<exact-native-membership>','exec'),scope);fast=scope['get_dropout_non_zero_genes']
 rng=np.random.default_rng(20261130);x=rng.poisson(.7,(64,80)).astype(np.float32);x[:,::3]=0
 labels=np.repeat(['ctrl','A+ctrl','B+ctrl','A+B'],16);obs=pd.DataFrame(dict(condition=labels,condition_name=['ctx_'+p for p in labels]));a=ad.AnnData(sparse.csr_matrix(x),obs=obs);a.uns['rank_genes_groups_cov_all']={'ctx_'+p:a.var_names[rng.permutation(a.n_vars)].tolist() for p in np.unique(labels)}
 left=original(a.copy());right=fast(a.copy());keys=['top_non_dropout_de_20','non_dropout_gene_idx','non_zeros_gene_idx','top_non_zero_de_20']
 for k in keys:
  assert left.uns[k].keys()==right.uns[k].keys()
  for p in left.uns[k]:np.testing.assert_array_equal(left.uns[k][p],right.uns[k][p])
 out.write_text(json.dumps(dict(status='passed',change='Reuse identical per-condition CSR means already computed natively, avoiding AnnData view/category reconstruction; native first-20 selection with sets and early exit; same ordered outputs',all_native_output_dictionaries_identical=True,test_response_used=False),indent=2));return fast

def slim_graph_metadata(data,z,out):
 import anndata as ad,torch
 def slim(a,control=False):
  return ad.AnnData(a.X,obs=a.obs[[]].copy() if control else a.obs[['condition','condition_name']].astype(str).copy(),var=a.var.copy(),uns={} if control else {'rank_genes_groups_cov_all':a.uns['rank_genes_groups_cov_all']})
 original_ctrl=data.ctrl_adata;conditions=z.obs.condition.astype(str).to_numpy();names=[c for c in dict.fromkeys(conditions) if c!='ctrl'][:2]+['ctrl'];ix=np.concatenate([np.flatnonzero(conditions==c)[:8] for c in names]);test=z[ix].copy();state=np.random.get_state();np.random.seed(20261130)
 left=[g for c in test.obs.condition.astype(str).unique() for g in data.create_cell_graph_dataset(test,c)]
 data.ctrl_adata=slim(original_ctrl,True);minimal=slim(test);np.random.seed(20261130)
 right=[g for c in minimal.obs.condition.astype(str).unique() for g in data.create_cell_graph_dataset(minimal,c)]
 assert len(left)==len(right)
 for a,b in zip(left,right):
  for key,value in a:
   if torch.is_tensor(value):torch.testing.assert_close(value,b[key],rtol=0,atol=0)
   else:np.testing.assert_equal(value,b[key])
 np.random.set_state(state)
 out.write_text(json.dumps(dict(status='passed',n_graphs=len(left),change='Keep only condition/condition_name for graph factory and expression-only controls; identical native factory tensors and identical random control draws',all_tensor_values_bitwise_equal=True,test_response_used=False),indent=2));return slim(z)
