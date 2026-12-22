import pathlib,h5py,numpy as np,time
from scipy import sparse
R=pathlib.Path('/cluster2/huanglab/hluo/PerturbMAGE/gene_supplement')
src='/cluster3/labData/rchen/ePerturb/data/raw/scperturb/NormanWeissman2019_filtered.h5ad'
t= time.monotonic()
with h5py.File(src) as f:
 genes=np.load(R/'data/condition_means.npz')['gene_names'].astype(str)
 raw=f['var/_index'][:].astype(str); lookup={g:i for i,g in enumerate(raw)}; cols=[lookup[g] for g in genes]
 ptr=f['X/indptr'][:]; n=len(f['obs/ncounts']); totals=f['obs/ncounts'][:]
 order=np.argsort(cols); blocks=[]
 for st in range(0,len(cols),256):
  ix=order[st:st+256]; cc=np.array(cols)[ix]; lo,hi=int(cc.min()),int(cc.max())+1
  # Read only selected contiguous columns individually within each bounded range.
  for j in ix:
   c=cols[j]; a,b=int(ptr[c]),int(ptr[c+1]); dat=f['X/data'][a:b].astype(np.float32); row=f['X/indices'][a:b]
   dat=np.log1p(dat*1e4/np.maximum(totals[row],1)).astype(np.float32)
   blocks.append((int(j),row,dat))
  if st%1024==0: print('columns',st,'elapsed',round(time.monotonic()-t,1),flush=True)
 blocks.sort(key=lambda x:x[0]); lengths=np.array([len(x[1]) for x in blocks]); pp=np.r_[0,np.cumsum(lengths)]
 x=sparse.csc_matrix((np.concatenate([x[2] for x in blocks]),np.concatenate([x[1] for x in blocks]),pp),shape=(n,len(genes))).tocsr()
 codes=f['obs/perturbation/codes'][:]
 assert np.array_equal(f['obs/perturbation/categories'][:].astype(str),np.where(np.load(R/'data/condition_means.npz')['conditions']=='ctrl','control',np.load(R/'data/condition_means.npz')['conditions']))
 sparse.save_npz(R/'data/native_cells.npz',x,compressed=True);np.save(R/'data/cell_condition_codes.npy',codes)
print('native cells ready',x.shape,'seconds',time.monotonic()-t,flush=True)
