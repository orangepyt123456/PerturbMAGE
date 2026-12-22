import json,urllib.request,hashlib
from pathlib import Path
import numpy as np,h5py
R=Path('/cluster3/labData/rchen/ePerturb');O=R/'reports/gene_1207';out={}
for name in ['scgpt','geneformer','scfoundation']:
 p=R/'data/processed/priors/k562_v1/fm_embeddings/gene_v1'/('fm_'+name+'_token_v1.npz');q=np.load(p,allow_pickle=True)
 out[name]={'path':str(p),'arrays':{k:dict(shape=list(q[k].shape),dtype=str(q[k].dtype),sample=q[k].astype(str).ravel()[:2].tolist() if q[k].dtype.kind in ['U','S','O'] else None) for k in q.files}}
for name in ['ReplogleWeissman2022_K562_essential','ReplogleWeissman2022_rpe1']:
 with h5py.File(R/'data/raw/scperturb'/(name+'.h5ad'),'r') as f:
  # A few cells from already-exposed development sources, never a fresh holdout.
  x=np.asarray(f['X'][:3,:],float);out[name]={'min':float(x.min()),'max':float(x.max()),'noninteger_fraction':float(np.mean(np.abs(x-np.round(x))>1e-6)),'row_sums':x.sum(1).tolist()}
(O/'interface_probe.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2),flush=True)
for url in ['https://api.github.com/repos/welch-lab/PerturbNet/contents/notebooks/Tutorial_PerturbNet_Genetic.ipynb','https://cdn.jsdelivr.net/gh/welch-lab/PerturbNet@main/notebooks/Tutorial_PerturbNet_Genetic.ipynb']:
 try:
  data=urllib.request.urlopen(url,timeout=25).read();q=json.loads(data)
  if 'content' in q:
   import base64
   data=base64.b64decode(q['content'])
  assert 'cells' in json.loads(data);(O/'Tutorial_PerturbNet_Genetic.ipynb').write_bytes(data);print('NOTEBOOK_OK',len(data),flush=True);break
 except Exception as e:print('NOTEBOOK_RETRY',str(e),flush=True)
