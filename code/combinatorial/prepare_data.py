import json, pathlib, time
import h5py, numpy as np
from scipy import sparse
R=pathlib.Path('/cluster2/huanglab/hluo/PerturbMAGE/gene_supplement')
S=pathlib.Path('/cluster3/labData/rchen/ePerturb')
src=S/'data/raw/scperturb/NormanWeissman2019_filtered.h5ad'
def dec(x): return np.asarray(x).astype(str)
def dump(p,x): p.write_text(json.dumps(x,indent=2))
start=time.time()
with h5py.File(src,'r') as f:
 cat=dec(f['obs/perturbation/categories'][:]); codes=f['obs/perturbation/codes'][:].astype(int)
 assert codes.min()>=0
 rawgenes=dec(f['var/_index'][:]); total=f['obs/ncounts'][:].astype(float)
 ptr=f['X/indptr'][:]; n=len(codes); ng=len(rawgenes)
 assert tuple(f['X'].attrs['shape'])==(n,ng)
 old=S/'data/processed/benchmarks/gene_1207/datasets/k562'
 gene_names=np.array(json.loads((old/'gene_metadata.json').read_text())['gene_names'])
 lookup={g:i for i,g in enumerate(rawgenes)}
 gene_names=np.array(list(dict.fromkeys(g for g in gene_names if g in lookup)))
 assert len(set(gene_names))==len(gene_names)
 selected={lookup[g]:j for j,g in enumerate(gene_names)}
 counts=np.bincount(codes,minlength=len(cat))
 # Cell library sizes are independently checked against the sparse count matrix.
 totals=np.zeros(n)
 for a in range(0,ng,256):
  b=min(a+256,ng); l,h=int(ptr[a]),int(ptr[b])
  totals+=np.bincount(f['X/indices'][l:h],weights=f['X/data'][l:h],minlength=n)
 print('library size max discrepancy',float(np.max(abs(totals-total))),flush=True)
 assert np.allclose(totals,total), 'ncounts differs from X; inspect normalization'
 group=sparse.csr_matrix((1/counts[codes],(codes,np.arange(n))),shape=(len(cat),n))
 out=np.zeros((len(cat),len(gene_names)),np.float32)
 for a in range(0,ng,256):
  b=min(a+256,ng); cols=[j for j in range(a,b) if j in selected]
  if not cols: continue
  l,h=int(ptr[a]),int(ptr[b]); ix=f['X/indices'][l:h]; dat=f['X/data'][l:h].astype(np.float64)
  block=sparse.csc_matrix((dat,ix,ptr[a:b+1]-l),shape=(n,b-a)).tocsc()
  block=block[:,np.array(cols)-a].tocsc()
  block.data=np.log1p(block.data*1e4/np.maximum(totals[block.indices],1))
  out[:,[selected[j] for j in cols]]=(group@block).toarray()
  if a%4096==0: print('gene block',a,'/',ng,'elapsed',round(time.time()-start,1),flush=True)
conditions=['ctrl' if c=='non-targeting' else c for c in cat]
# Normalize the control name from actual metadata.
control=[i for i,c in enumerate(cat) if c.lower() in ('ctrl','control','non-targeting','non_targeting','non-targeting_control')]
assert len(control)==1,(cat[-10:],control)
conditions[control[0]]='ctrl'
np.savez_compressed(R/'data/condition_means.npz',conditions=np.array(conditions),gene_names=gene_names,mean_logrna=out,cell_counts=counts)
dump(R/'data/aggregation.json',dict(source=str(src),normalization='per-cell counts / total * 10000, log1p, then condition mean',n_cells=n,n_genes_raw=ng,n_genes_panel=len(gene_names),seconds=time.time()-start,control=conditions[control[0]]))
print('DONE',out.shape,conditions[control[0]],flush=True)
