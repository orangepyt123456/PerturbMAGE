"""New dev-role files from historically exposed RNA. No fresh-blind assertion."""
import sys,json,pickle,hashlib
from pathlib import Path
R=Path('/cluster3/labData/rchen/ePerturb');sys.path.insert(0,str(R/'scripts'))
import numpy as np,pandas as pd,anndata as ad,h5py
from scipy import sparse
B=R/'data/processed/benchmarks/gene_1207'
CTX=dict(k562='K562',rpe1='RPE1',hepg2='HepG2')

def hepg2_cells(p,source):
 a=ad.read_h5ad(source/'cells_development.h5ad');rows=np.load(source/'test_source_rows.npy');D=source.parents[2]/'independent_sealed'
 # The old test was opened/scored. Do not call the old sealed-data accessor.
 assert (source.parents[1]/'independent_test_opened.json').exists()
 meta=pd.read_csv(D/'cell_roles.csv.gz').set_index('source_row_index').loc[rows];tm=pd.read_csv(source/'metadata_supported_targets.csv');mapping=dict(zip(tm.canonical_target,tm.condition));labels=np.array([mapping[g] for g in meta.canonical_target])
 panel=np.load(source/'panel_source_gene_indices.npy');parts=[]
 with h5py.File(D/'hepg2_arc_raw_singlecell.h5ad','r') as f:
  assert isinstance(f['X'],h5py.Dataset)
  for start in range(0,len(rows),1024):
   x=np.asarray(f['X'][rows[start:start+1024],:],np.float32);total=x.sum(1);assert np.min(x)>=0 and (total>0).all();x*=1e4/total[:,None];np.log1p(x,out=x);parts.append(sparse.csr_matrix(x[:,panel]))
 obs=pd.DataFrame({'condition':labels,'condition_name':labels,'cell_type':'HepG2','role':'historically_opened_test'},index=['hepg2_cell_'+str(i) for i in rows]);t=ad.AnnData(sparse.vstack(parts,format='csr'),obs=obs,var=a.var.copy())
 z=ad.concat([a,t],join='inner',merge='same');z.var=a.var.copy();assert z.obs_names.is_unique
 return z

def prepare(name):
 p=B/'datasets'/name;info=json.load(open(p/'source.json'));source=Path(info['source']);cs=json.load(open(p/'conditions.json'));genes=json.load(open(p/'gene_metadata.json'))
 if all((p/'development'/str(s)/'completed.json').exists() for s in [120701,120702,120703]):return
 a=hepg2_cells(p,source) if name=='hepg2' else ad.read_h5ad(source/'cells.h5ad')
 a.X=sparse.csr_matrix(a.X);a.layers.clear();a.raw=None;a.uns={};a=a[a.obs.condition.astype(str).isin(cs+['ctrl'])].copy()
 assert a.var.gene_name.astype(str).tolist()==genes['gene_names'];assert set(a.obs.condition.astype(str))==set(cs+['ctrl'])
 q=np.load(p/'truth_all.npz');mu=q['mean_logrna'];truth=dict(zip(q['conditions'].astype(str),mu));degs=json.load(open(p/'degs_all.json'));go=pickle.load(open(R/'data/raw/paper_benchmark_v14/gene2go_all.pkl','rb'));external=pickle.load(open(R/'data/raw/paper_benchmark_v14/essential_all_data_pert_genes.pkl','rb'));vocab=sorted((set(external)|{c.split('+')[0] for c in cs})&set(go))
 import run_gears_v13 as helper
 helper.B=B/'gears_resources'/name;helper.B.mkdir(parents=True,exist_ok=True);helper.go_edges(vocab,go)
 for seed in [120701,120702,120703]:
  out=p/'development'/str(seed);out.mkdir(parents=True,exist_ok=True)
  if (out/'completed.json').exists():continue
  roles=json.load(open(p/f'split_{seed}.json'))['roles'];allowed=roles['train']+roles['val']+['ctrl'];z=a[a.obs.condition.astype(str).isin(allowed)].copy();labels=z.obs.condition.astype(str).to_numpy();z.obs['role']=np.where(np.isin(labels,roles['val']),'val','train');z.obs['cell_type']=CTX[name];z.obs['condition_name']=labels
  for c in ['condition','condition_name','cell_type','role']:z.obs[c]=z.obs[c].astype('category')
  assert not set(labels)&set(roles['test']);z.write_h5ad(out/'cells_development.h5ad')
  cc=['ctrl']+sorted(set(allowed)-{'ctrl'});np.savez_compressed(out/'truth_development.npz',conditions=np.array(cc),mean_logrna=np.stack([truth[c] for c in cc]),gene_names=np.array(genes['gene_names']),gene_ids=np.array(genes['gene_ids']))
  (out/'degs.json').write_text(json.dumps({c:degs[c] for c in cc if c!='ctrl'}));pickle.dump(set(vocab),open(out/'metadata_pert_genes.pkl','wb'))
  # Confirm single-cell inputs reproduce the common truth/control normalization.
  for c in ['ctrl',roles['train'][0],roles['val'][0]]:np.testing.assert_allclose(np.asarray(z.X[labels==c].mean(0)).ravel(),truth[c],rtol=1e-5,atol=2e-6)
  (out/'completed.json').write_text(json.dumps(dict(status='passed',name=name,context=CTX[name],n_cells=z.n_obs,n_development_cells=z.n_obs,n_genes=z.n_vars,n_train_cells=int((z.obs.role=='train').sum()),n_val_cells=int((z.obs.role=='val').sum()),development_reuse=True,new_blind_test=False,test_cells_in_file=0,control='same historical training-control reference for all methods',source=str(source)),indent=2));print('CELLS_1207_READY',name,seed,z.shape,flush=True)
if __name__=='__main__':
 for name in sys.argv[1:] or CTX:prepare(name)
