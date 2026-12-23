"""Shared train-only selection and native-output alignment for external methods."""
import os,sys,json,pickle,hashlib
from pathlib import Path
import numpy as np,pandas as pd,anndata as ad
from scipy import sparse
R=Path('/cluster3/labData/rchen/ePerturb');sys.path.insert(0,str(R/'scripts'))
M=R/'data/metadata/gene_v1_2';L=R/'data/processed/labels/gene_v1_2';B=R/'data/processed/benchmarks/gene_v1_3'
S=B/'native_cells';records=json.load(open(L/'manifest.json'));sources=json.load(open(M/'adapters/cell_sources.json'));genes=np.load(L/'ensembl_ids.npy');GI={g:i for i,g in enumerate(genes)}
from build_gene_eval_v1 import load_universe
U=load_universe()

def direction(r):return 1 if 'Norman' in r['dataset'] or 'CRISPRa' in r['dataset'] else -1
def label(r):return '+'.join(U[g] for g in r['ensembl_target'].split(';'))+('+ctrl' if r['n_targets']==1 else '')
def genept():
 q=pickle.load(open(R/'data/raw/priors/GenePT_gene_embedding_ada_text.pickle','rb'))
 a=pd.DataFrame.from_dict(q,orient='index').astype(np.float32);a.loc['ctrl']=0.;return a

def get_data(fold,context=None,sign=None,extra_genes=None,metadata_only=False):
 """Returns train/inner cells only. Candidate/test cases never materialized."""
 suffix='' if not extra_genes else '_'+hashlib.sha256('|'.join(sorted(extra_genes)).encode()).hexdigest()[:12]
 cache=B/'native_inputs'/fold/('cells'+suffix+'.h5ad')
 if context is None and sign is None and cache.exists():return ad.read_h5ad(cache,backed='r' if metadata_only else None),np.load(M/(fold+'_roles.npy'))
 roles=np.load(M/(fold+'_roles.npy'));aa=[]
 for fn,s in sources.items():
  context_=next(r['cell_context'] for r in records if r['dataset']==fn)
  if context is not None and context_!=context:continue
  if sign is not None and (1 if 'Norman' in fn or 'CRISPRa' in fn else -1)!=sign:continue
  idx=np.array([i for i,r in enumerate(records) if r['dataset']==fn and roles[i]=='train'])
  if not len(idx):continue
  a=ad.read_h5ad(S/(fn+'.sample.h5ad'));a.layers.clear();p=a.obs.profile_row.to_numpy();is_case=p>=0;keep=~is_case;keep[is_case]=np.isin(roles[p[is_case]],['train','inner_val'])
  z=a[keep].copy();pp=z.obs.profile_row.to_numpy();z.obs['role']=['train' if p<0 else str(roles[p]) for p in pp];aa.append(z)
 if not aa:raise ValueError('no native training cells for context/direction')
 # Native measured intersection, no zero-filled artificial genes across studies.
 common=set(aa[0].var_names)
 for a in aa[1:]:common&=set(a.var_names)
 for fn in {records[i]['dataset'] for i in np.flatnonzero(roles=='test') if context is None or records[i]['cell_context']==context}:
  z=ad.read_h5ad(S/(fn+'.sample.h5ad'),backed='r');common&=set(z.var_names);z.file.close()
 # One-to-one HGNC mapping for libraries that require symbols.
 counts=pd.Series([U[g] for g in common]).value_counts();common=sorted(g for g in common if counts[U[g]]==1 and U[g] not in ['ctrl','control'] and '+' not in U[g])
 a=ad.concat([z[:,common] for z in aa],join='inner',merge='same');a.var['gene_name']=[U[g] for g in a.var_names]
 del aa
 train=a.obs.role.to_numpy()=='train';x=a.X[train];mean=np.asarray(x.mean(0)).ravel();var=np.asarray(x.power(2).mean(0)).ravel()-mean**2
 selected=np.sort(np.argsort(var,kind='stable')[-min(2000,a.n_vars):])
 if extra_genes:selected=np.union1d(selected,np.flatnonzero(a.var_names.isin(extra_genes)))
 a=a[:,selected].copy();a.layers.clear();assert all(roles[int(i)]!='test' for i in a.obs.profile_row if i>=0)
 a.obs['perturbation']=a.obs.condition.astype(str).str.replace('+ctrl','',regex=False).replace('ctrl','control')
 a.obs['stratum']=a.obs.cell_type.astype(str)+'|'+a.obs.condition_stratum.astype(str)
 if context is None and sign is None:
  cache.parent.mkdir(parents=True,exist_ok=True);tmp=cache.with_name('cells_'+str(os.getpid())+'.tmp.h5ad');a.write_h5ad(tmp,compression='gzip');tmp.replace(cache)
 return a,roles

def controls(record,panel,limit=128):
 fn=record['dataset'];a=ad.read_h5ad(S/(fn+'.sample.h5ad'),backed='r');ix=(a.obs.profile_row.to_numpy()==-2)&(a.obs.condition_stratum.astype(str).to_numpy()==record['condition']);z=a[ix,list(panel)].to_memory();a.file.close();return z[:limit].copy()

def logfc(cell_log_expression,ctrl):
 # Models predict log1p total10k. Back-transform per cell BEFORE pseudobulk.
 p=np.asarray(cell_log_expression,dtype=np.float64);p=np.maximum(np.expm1(np.clip(p,-20,20)),0).mean(0)
 x=ctrl.X.toarray() if sparse.issparse(ctrl.X) else np.asarray(ctrl.X);c=np.expm1(x.astype(np.float64)).mean(0)
 return np.log2((p+1)/(c+1)).astype(np.float32)

def register(out,fold,model,panel,supported,reason,extra=None):
 out.mkdir(parents=True,exist_ok=True);np.save(out/'native_gene_ids.npy',np.array(panel));np.save(out/'supported_profile_rows.npy',np.array(supported,dtype=int))
 q=dict(fold=fold,model=model,native_genes=len(panel),supported_profile_rows=[int(x) for x in supported],coverage_reason=reason,selection='Training metadata, native API and native vocabularies only; no test-error-based filtering',training_budget=json.load(open(B/'protocol.json'))['external_budget'],extra=extra or {})
 (out/'coverage_contract.json').write_text(json.dumps(q,indent=2));return q

def save_score(out,fold,model,panel,rows,pred):
 from metrics_v12 import score_profile
 contract=json.load(open(out/'coverage_contract.json'));assert list(map(int,rows))==contract['supported_profile_rows'];assert np.isfinite(pred).all()
 np.savez_compressed(out/'predictions.npz',fold=np.array(fold),ensembl_ids=np.array(panel),perturbation_id=np.array([records[i]['perturbation_id'] for i in rows]),log2fc_pred=np.asarray(pred,np.float32))
 roles=np.load(M/(fold+'_roles.npy'));Y=np.load(L/'log2fc.npy',mmap_mode='r');Q=np.load(L/'fdr.npy',mmap_mode='r');cols=np.array([GI[g] for g in panel]);scores=[]
 for i,p in zip(rows,pred):
  y=Y[i,cols];q=Q[i,cols];ok=np.isfinite(y);s=score_profile(y,p,q,ok);s.update(mse=float(np.mean((y[ok]-p[ok])**2)),mae=float(np.mean(abs(y[ok]-p[ok]))),gene_coverage=float(ok.sum()/np.isfinite(Y[i]).sum()),observed_genes=int(np.isfinite(Y[i]).sum()));s.update({k:records[i][k] for k in ['perturbation_id','dataset','cell_context','condition','n_targets','ensembl_target','n_cells','n_controls']});s['row']=int(i);scores.append(s)
 summary={}
 for k in ['pearson','spearman','direction','accuracy3','mse','mae','gene_coverage']:
  v=[s[k] for s in scores if s[k] is not None];summary[k]=dict(n=len(v),mean=float(np.mean(v)) if v else None,median=float(np.median(v)) if v else None)
 (out/'metrics.json').write_text(json.dumps(dict(fold=fold,model=model,n_test=int((roles=='test').sum()),n_predictions=len(rows),profile_coverage=float(len(rows)/max(1,(roles=='test').sum())),summary=summary,per_profile=scores),indent=2))
 trained=bool(json.load(open(out/'training.json'))) if (out/'training.json').exists() else False
 (out/'completed.json').write_text(json.dumps(dict(status='passed' if rows else 'not_applicable',trained=trained,n_predictions=len(rows))))
