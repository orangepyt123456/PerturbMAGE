import json, urllib.request
from pathlib import Path
import h5py
R=Path('/cluster3/labData/rchen/ePerturb'); O=R/'reports/gene_1207';O.mkdir(parents=True,exist_ok=True)
out={}
for key in ['ReplogleWeissman2022_K562_essential','ReplogleWeissman2022_rpe1']:
 p=R/'data/raw/scperturb'/(key+'.h5ad')
 with h5py.File(p,'r') as f:
  def info(x):
   return {'kind':type(x).__name__,'shape':list(x.shape) if hasattr(x,'shape') else list(x.attrs.get('shape',[])),'encoding':str(x.attrs.get('encoding-type','')),'children':list(x.keys())[:30] if isinstance(x,h5py.Group) else []}
  out[key]={'bytes':p.stat().st_size,'X':info(f['X']),'layers':{k:info(v) for k,v in f.get('layers',{}).items()},'obs_fields':list(f['obs'].keys()),'var_fields':list(f['var'].keys())}
for rec in ['15215414','15213619','14217682']:
 try:
  q=json.load(urllib.request.urlopen('https://zenodo.org/api/records/'+rec,timeout=30));out[rec]={'title':q['metadata']['title'],'license':q['metadata'].get('license'),'files':[{k:f.get(k) for k in ['key','size','checksum','links']} for f in q.get('files',[])]}
 except Exception as e:out[rec]={'error':str(e)}
try:
 u='https://raw.githubusercontent.com/welch-lab/PerturbNet/main/notebooks/Tutorial_PerturbNet_Genetic.ipynb'
 data=urllib.request.urlopen(u,timeout=45).read();(O/'Tutorial_PerturbNet_Genetic.ipynb').write_bytes(data);out['notebook_bytes']=len(data)
except Exception as e:out['notebook_error']=str(e)
(O/'source_probe.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
