"""Frozen STATIC gene representations + the same supervised RNA Ridge head.

These are not native zero-shot perturbation predictors or contextual-cell FM
inference. No projection, no other-model embedding, no K562 cell vector, and no
identity fallback is added. Unknown targets remain explicitly unsupported.
"""
import sys,json,pickle,hashlib,argparse,os
from pathlib import Path
import numpy as np
from full_stack_1207 import StrictStack
R=Path('/cluster3/labData/rchen/ePerturb');B=R/'data/processed/benchmarks/gene_1207'
TOKEN=R/'data/processed/priors/k562_v1/fm_embeddings/gene_v1'
TEXT=R/'data/raw/priors/GenePT_gene_embedding_ada_text.pickle'
LABELS={'genept':'Frozen-GenePT-Ridge','scgpt':'Frozen-scGPT-token-Ridge',
        'geneformer':'Frozen-Geneformer-token-Ridge','scfoundation':'Frozen-scFoundation-token-Ridge'}
GENEPT_DIM=1536
# Confirmed in the parent's remotely collected interface_probe.json, 2026-12-07.
DEFAULT_SCHEMA={m:dict(embedding_key='embedding',gene_id_key='ensembl_id',id_type='ensembl',expected_dim=d,expected_n_genes=n,provenance='Frozen learned static gene-token archive, full stored dimension; not contextual transformer inference or native zero-shot perturbation prediction') for m,d,n in [('scgpt',512,21634),('geneformer',256,18875),('scfoundation',768,18205)]}

def sha(path):
 h=hashlib.sha256()
 with path.open('rb') as f:
  for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
 return h.hexdigest()

def source_sha(path):
 cache=B/'frozen_representation_sources';cache.mkdir(parents=True,exist_ok=True);key=hashlib.sha256(str(path.resolve()).encode()).hexdigest();dest=cache/(key+'.json');lock=cache/(key+'.lock')
 with lock.open('a') as guard:
  try:
   import fcntl
   fcntl.flock(guard,fcntl.LOCK_EX)
  except ImportError:pass
  st=path.stat();identity=dict(path=str(path.resolve()),size=st.st_size,mtime_ns=st.st_mtime_ns,ctime_ns=st.st_ctime_ns)
  if dest.exists():
   old=json.load(open(dest))
   if old.get('identity')==identity:return old['sha256']
  digest=sha(path);tmp=dest.with_suffix(f'.{os.getpid()}.tmp');tmp.write_text(json.dumps(dict(identity=identity,sha256=digest),indent=2));tmp.replace(dest);return digest

def probe():
 result={}
 for model in ['scgpt','geneformer','scfoundation']:
  p=TOKEN/f'fm_{model}_token_v1.npz';q=np.load(p,allow_pickle=True);arrays={}
  for k in q.files:
   x=q[k];rec=dict(shape=list(x.shape),dtype=str(x.dtype))
   if x.ndim==1 and x.dtype.kind in ['O','U','S']:rec['first_IDs']=[str(v) for v in x[:3]]
   arrays[k]=rec
  result[model]=dict(path=str(p),sha256=sha(p),arrays=arrays,
     sidecar_names=[f.name for f in TOKEN.glob('*') if f.suffix in ['.json','.md']])
 d=pickle.load(open(TEXT,'rb'));k=next(iter(d));v=np.asarray(d[k]);result['genept']=dict(path=str(TEXT),sha256=sha(TEXT),container_type=type(d).__name__,n_keys=len(d),first_key=str(k),first_vector_shape=list(v.shape),first_vector_dtype=str(v.dtype))
 print(json.dumps(result,indent=2))

def representations(model,conditions,schema):
 # Target mapping comes from the project canonical gene annotation only.
 from run_eperturb_paper_v14 import ensg,U,aliases
 if model=='genept':
  source=TEXT;mapping=pickle.load(open(source,'rb'));dims={np.asarray(v).size for v in mapping.values()};assert len(dims)==1;dim=dims.pop();assert dim==GENEPT_DIM,'GenePT native dimension differs from the verified 1536-dimensional source'
  def lookup(symbol):
   candidates=[symbol,aliases.get(symbol,symbol),U.get(ensg(symbol),'')]
   key=next((x for x in candidates if x in mapping),None)
   return np.asarray(mapping[key],np.float32).reshape(-1) if key is not None else None
  extraction='Published GenePT text-gene vectors, full stored dimension'
 else:
  assert model in schema,'Explicit remotely verified schema required'
  spec=schema[model];source=TOKEN/f'fm_{model}_token_v1.npz';q=np.load(source,allow_pickle=True)
  ek=spec['embedding_key'];ik=spec['gene_id_key'];assert ek in q.files and ik in q.files
  matrix=np.asarray(q[ek],np.float32);ids=np.asarray(q[ik]).astype(str);assert matrix.ndim==2 and ids.ndim==1 and len(ids)==len(matrix)
  dim=matrix.shape[1];assert dim==int(spec['expected_dim']);assert len(matrix)==int(spec.get('expected_n_genes',len(matrix)));id_type=spec['id_type'];assert id_type in ['ensembl','symbol']
  if id_type=='ensembl':ids=np.array([x.split('.')[0] for x in ids])
  unique,counts=np.unique(ids,return_counts=True);duplicate=set(unique[counts>1]);index={g:i for i,g in enumerate(ids) if g not in duplicate}
  def lookup(symbol):
   key=ensg(symbol) if id_type=='ensembl' else symbol
   return matrix[index[key]] if key in index else None
  extraction=spec.get('provenance','Frozen static gene-token vector archive; contextual model inference is not performed')
 rows=[];vectors=[];missing=[]
 for i,c in enumerate(conditions):
  symbols=[x for x in c.split('+') if x!='ctrl'];assert len(symbols)==1,'This protocol is single-gene CRISPRi only'
  v=lookup(symbols[0])
  if v is None:missing.append(dict(row=i,condition=c,reason='out_of_representation_vocabulary_or_duplicate_ID'));continue
  if v.shape!=(dim,) or not np.isfinite(v).all() or np.linalg.norm(v)<=1e-12:missing.append(dict(row=i,condition=c,reason='invalid_or_zero_norm_stored_vector'));continue
  rows.append(i);vectors.append(v)
 assert vectors,'No eligible native representation vectors'
 return np.array(rows,int),np.stack(vectors),missing,dict(source=str(source),source_sha256=source_sha(source),dimension=int(dim),extraction=extraction,projection='none',mixed_other_models=False,cell_context_vector=False,zero_shot=False,supervised_RNA_head=True)

def run(name,split_seed,training_seed,model,schema):
 assert name in ['k562','rpe1','hepg2'] and split_seed in [120701,120702,120703] and training_seed in [1,2,3]
 p=B/'datasets'/name;out=B/'results'/name/str(split_seed)/str(training_seed)/LABELS[model];out.mkdir(parents=True,exist_ok=True)
 if (out/'completed.json').exists() and (out/'prediction_freeze.json').exists():return
 s=json.load(open(p/f'split_{split_seed}.json'));conditions=json.load(open(p/'conditions.json'));genes=json.load(open(p/'gene_metadata.json'))['gene_names'];Y=np.load(p/f'Y_training_{split_seed}.npy');assert np.isnan(Y[np.r_[s['val_idx'],s['test_idx']]]).all();panels={int(k):v for k,v in json.load(open(p/f'panels_training_{split_seed}.json')).items()}
 rows,X,missing,origin=representations(model,conditions,schema);pos={int(old):i for i,old in enumerate(rows)}
 mapped={role:np.array([pos[i] for i in s[role+'_idx'] if i in pos],int) for role in ['train','val','test']};tr=mapped['train'];va=mapped['val'];te=mapped['test'];coveredY=Y[rows];coveredpanels={int(i):panels[int(rows[i])] for i in tr};assert len(tr)>=9
 context=StrictStack(X,coveredY,[],tr,coveredpanels,seed=split_seed*10+training_seed);head=context.post_fit(tr);q=np.r_[va,te];Z=(X[q]-head['feature_mean'])/head['feature_scale']-head['centered_feature_mean'];pred=Z@head['coef']+head['intercept'];control=np.load(p/'control_mean.npy');nv=len(va)
 for rr,pp,filename in [(va,pred[:nv],'validation_predictions.npz'),(te,pred[nv:],'predictions_pretest.npz')]:np.savez_compressed(out/filename,conditions=np.array([conditions[rows[i]] for i in rr]),mean_logrna=pp+control,gene_names=np.array(genes))
 pickle.dump(dict(head=head,representation=origin,covered_original_rows=rows,training_original_rows=rows[tr]),open(out/'model.pkl','wb'))
 coverage=dict(total_targets=len(conditions),represented_targets=len(rows),by_role={r:dict(total=len(s[r+'_idx']),represented=len(mapped[r])) for r in ['train','val','test']},unsupported=missing,unknown_predictions='omitted; never zero-filled',training_information='Only representation-supported training targets used; report this coverage difference and use matched query subsets for comparisons')
 (out/'coverage.json').write_text(json.dumps(coverage,indent=2));info=dict(status='predictions_ready_for_separate_scoring',model=LABELS[model],representation=origin,selected_alpha=head['alpha'],training_CV_scores=head['training_CV_scores'],training_seed=training_seed,head='Same train-standardized Ridge and 3fold train-only alpha grid as Post-only',alphas=[.01,.1,1.,10.,100.,1000.],development_reuse=True,test_RNA_in_fit=False,validation_RNA_used_for_fit=False,pretraining_overlap='unknown; static token archive provenance must be audited separately',comparison_scope='Representation-plus-supervised-head baseline, NOT released full foundation model zero-shot predictions')
 (out/'protocol.json').write_text(json.dumps(info,indent=2));(out/'access_audit.json').write_text(json.dumps(context.audit,indent=2));inventory={f.name:sha(f) for f in [out/'model.pkl',out/'validation_predictions.npz',out/'predictions_pretest.npz',out/'coverage.json',out/'protocol.json',out/'access_audit.json']};(out/'prediction_freeze.json').write_text(json.dumps(dict(status='frozen_before_separate_scoring',sha256=inventory,source_sha256=sha(Path(__file__))),indent=2));(out/'completed.json').write_text(json.dumps(info,indent=2));print('FROZEN_HEAD_DONE',name,split_seed,training_seed,LABELS[model],len(tr),len(te),flush=True)

if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('positionals',nargs='*');a.add_argument('--probe',action='store_true');a.add_argument('--name',choices=['k562','rpe1','hepg2']);a.add_argument('--split',type=int);a.add_argument('--seed',type=int);a.add_argument('--model',choices=list(LABELS));a.add_argument('--schema');args=a.parse_args()
 if args.probe:probe()
 else:
  schema=dict(DEFAULT_SCHEMA)
  if args.schema:schema.update(json.load(open(args.schema)))
  if args.positionals:
   assert len(args.positionals)==3 and not any([args.name,args.split,args.seed,args.model]),'Use either three positionals or named arguments'
   name,split,seed=args.positionals
   for model in LABELS:run(name,int(split),int(seed),model,schema)
  else:
   assert args.name and args.split and args.seed and args.model
   run(args.name,args.split,args.seed,args.model,schema)
