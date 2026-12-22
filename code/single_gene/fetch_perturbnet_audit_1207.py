"""Fetch official source and beta package metadata for audit; no fitting/install."""
import json,hashlib,io,zipfile,tarfile,ast,time
from pathlib import Path
import requests
R=Path('/cluster3/labData/rchen/ePerturb')
O=R/'data/processed/benchmarks/gene_1207/perturbnet_audit';O.mkdir(parents=True,exist_ok=True)
s=requests.Session();s.headers['User-Agent']='ePerturb-native-capability-audit'
def get(url):
 for attempt in range(3):
  try:
   r=s.get(url,timeout=40);r.raise_for_status();return r
  except requests.RequestException:
   if attempt==2:raise
   time.sleep(2)
def save(name,data):
 p=O/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(data);return hashlib.sha256(data).hexdigest()
report={'status':'audit_in_progress','training_performed':False,'environment_modified':False,'artifacts':{},'errors':{}}
def capture(key,fn):
 try:fn()
 except Exception as e:report['errors'][key]=str(e)
 (O/'audit_manifest.json').write_text(json.dumps(report,indent=2))
def github():
 api='https://api.github.com/repos/welch-lab/PerturbNet';commit=get(api+'/commits/main').json()['sha'];report['repository_commit']=commit
 tree=get(api+'/git/trees/'+commit+'?recursive=1').json();save('github_tree.json',json.dumps(tree,indent=2).encode());assert not tree.get('truncated',False)
 required=[x for x in tree['tree'] if x['type']=='blob' and (x['path'] in ['setup.py','requirements.txt'] or ('genotype' in x['path'].lower() and x['path'].endswith('.py')) or x['path'] in ['perturbnet/cinn/flow.py','perturbnet/cinn/flow_generate.py','perturbnet/data_vae/vae.py','perturbnet/util.py'])]
 for x in required:
  import base64
  q=get(api+'/git/blobs/'+x['sha']).json();data=base64.b64decode(q['content']);assert hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest()==x['sha']
  report['artifacts']['source_main/'+x['path']]={'sha256':save('source_main/'+x['path'],data),'gitblob_sha':x['sha']}
def beta():
 meta=get('https://pypi.org/pypi/PerturbNet/0.0.3b1/json').json();save('pypi_beta.json',json.dumps(meta,indent=2).encode());report['beta_requires_dist']=meta['info'].get('requires_dist');report['beta_python_requires']=meta['info'].get('requires_python')
 files=meta['urls'];wheels=[x for x in files if x['filename'].endswith('.whl')];f=(wheels or files)[0];assert f['size']<30*1024*1024,'Audit package too large'
 data=get(f['url']).content;assert hashlib.sha256(data).hexdigest()==f['digests']['sha256'];save(f['filename'],data)
 report['beta_archive']={k:f[k] for k in ['filename','url','size','digests']}
 if f['filename'].endswith('.whl'):
  z=zipfile.ZipFile(io.BytesIO(data));items=[(n,z.read(n)) for n in z.namelist() if n.endswith('.py') or n.endswith('METADATA')]
 else:
  z=tarfile.open(fileobj=io.BytesIO(data));items=[(m.name,z.extractfile(m).read()) for m in z.getmembers() if m.isfile() and (m.name.endswith('.py') or m.name.endswith('PKG-INFO'))]
 report['beta_classes']={}
 for name,content in items:
  if not any(k in name.lower() for k in ['flow','vae','setup','metadata','pkg-info','util']):continue
  assert '..' not in Path(name).parts
  save('source_beta/'+name,content)
  if name.endswith('.py'):
   try:
    tree=ast.parse(content.decode('utf8'));report['beta_classes'][name]=[n.name for n in tree.body if isinstance(n,ast.ClassDef)]
   except (SyntaxError,UnicodeDecodeError):pass
def weights():
 url='https://huggingface.co/api/datasets/cyclopeta/PerturbNet_reproduce/tree/main?recursive=true&limit=1000';entries=[]
 for page in range(10):
  r=get(url);entries.extend(r.json());n=r.links.get('next',{}).get('url')
  if not n:break
  url=n
 else:report['weights_tree_truncated']=True
 save('hf_weight_tree.json',json.dumps(entries,indent=2).encode());report['genotype_weight_candidates']=[x for x in entries if any(k in x.get('path','').lower() for k in ['geno','gene.npy','anno'])];report['weight_bytes_downloaded']=0
for key,fn in [('github',github),('beta',beta),('weights',weights)]:capture(key,fn)
report['status']='audit_metadata_complete' if not report['errors'] else 'audit_metadata_partial';(O/'audit_manifest.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2),flush=True)
