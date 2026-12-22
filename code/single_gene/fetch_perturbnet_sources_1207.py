import json,urllib.request,base64,concurrent.futures
from pathlib import Path
R=Path('/cluster3/labData/rchen/ePerturb');O=R/'reports/gene_1207/perturbnet_source';O.mkdir(parents=True,exist_ok=True)
FILES=['perturbnet/cinn/flow.py','perturbnet/cinn/flow_generate.py','perturbnet/util.py','perturbnet/data_vae/vae.py','requirements.txt','setup.py']
def fetch(path):
 try:
  q=json.load(urllib.request.urlopen('https://api.github.com/repos/welch-lab/PerturbNet/contents/'+path,timeout=45));data=base64.b64decode(q['content']);p=O/path;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(data);return {'path':path,'bytes':len(data),'git_blob_sha':q['sha']}
 except Exception as e:return {'path':path,'error':str(e)}
with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:res=list(ex.map(fetch,FILES))
(O/'fetch_manifest.json').write_text(json.dumps(res,indent=2));print(json.dumps(res,indent=2),flush=True)
