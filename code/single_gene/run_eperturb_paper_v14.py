"""New fits in paper log-RNA space; train-only fit, inner-only selection."""
import sys,copy,time
from paper_common_v14 import *
from gene_system_v12 import GENES,GI,propagate,activation,FeatureEncoder,K562_CHANNELS
from train_system_v12 import ObservedRidgeV12
from build_gene_eval_v1 import load_universe
G=R/'data/processed/graphs/gene_v1_2'
U=load_universe();aliases={'SARS':'SARS1','DARS':'DARS1','QARS':'QARS1','TARS':'TARS1','HARS':'HARS1','CARS':'CARS1','SRPR':'SRPRA','MARS':'MARS1','AARS':'AARS1','SLMO2':'PRELID3B'};si={}
for g,s in U.items():si.setdefault(s,[]).append(g)
def ensg(s):
 v=si.get(aliases.get(s,s),[]);return v[0] if len(v)==1 else None
def matrix_without(exclude,k562):
 cache=B/'ablation_graphs'/f'{exclude}_{k562}.npz';cache.parent.mkdir(parents=True,exist_ok=True)
 if cache.exists():return sparse.load_npz(cache)
 mats=[];meta=json.load(open(G/'manifest.json'))
 for cid,info in meta.items():
  if cid==exclude or (info['k562_specific'] and not k562):continue
  z=np.load(G/(cid+'.npz'));ok=(z['directed']!=0)&(abs(z['sign'])==1)&(z['score']>0);m=sparse.csr_matrix((z['score'][ok]*z['sign'][ok],(z['b'][ok],z['a'][ok])),shape=(len(GENES),len(GENES)));v=np.asarray(abs(m).sum(0)).ravel();m=m@sparse.diags(np.divide(1,v,out=np.zeros_like(v),where=v>0))
  if m.nnz:mats.append(m)
 total=sum(mats,sparse.csr_matrix((len(GENES),len(GENES))))/max(1,len(mats));v=np.asarray(abs(total).sum(0)).ravel();total=total@sparse.diags(1/np.maximum(v,1));sparse.save_npz(cache,total);return total
def run(name,seed):
 _,roles,t,degs,genes=load(name,seed,False);out=B/'eperturb_fits'/name/str(seed);out.mkdir(parents=True,exist_ok=True);ctx='RPE1' if 'rpe1' in name else 'K562';dataset='Norman' if name=='norman' else name;records=[];conds=[];excluded=[]
 for c in sorted(t):
  if c=='ctrl':continue
  tg=[ensg(s) for s in c.split('+') if s!='ctrl']
  if not all(g in GI for g in tg):excluded.append(c);continue
  records.append(dict(ensembl_target=';'.join(tg),cell_context=ctx,condition='default',dataset=dataset));conds.append(c)
 enc=pickle.load(open(R/'data/processed/features/gene_v1_2/encoder.pkl','rb'));key=ctx+'|default'
 if key not in enc.ctx:enc.ctx[key]=len(enc.ctx);enc.contexts.append(key)
 tr=np.array([i for i,c in enumerate(conds) if c in roles['train']],int);va=np.array([i for i,c in enumerate(conds) if c in roles['val']],int);te=np.array([i for i,c in enumerate(conds) if c in roles['test']],int);assert len(tr)>1 and len(va)>0
 y=np.stack([t[c]-t['ctrl'] for c in conds]);dix=[np.asarray(degs[conds[i]]['nonself'],int) for i in va]
 def vloss(p):
  return float(np.mean([np.mean((p[j,ix]-y[i,ix])**2)/max(np.mean(y[i,ix]**2),1e-15) for j,(i,ix) in enumerate(zip(va,dix))]))
 variants=['Full','Post-only']+['Full_without_'+str(c) for c in enc.cids]
 for variant in variants:
  o=B/'results'/name/str(seed)/variant
  if (o/'completed.json').exists():continue
  xf=B/'datasets'/name/(variant+'_X.npy')
  if xf.exists():X=np.load(xf)
  else:
   e=copy.copy(enc)
   if variant.startswith('Full_without_'):
    cid=variant[len('Full_without_'):];e.stats=enc.stats.copy();e.stats[:,enc.cids.index(cid),:]=0;e.generic=matrix_without(cid,False);e.k562=matrix_without(cid,True)
   X=e.encode(records)
   if variant=='Post-only':X[:,enc.groups['graph']]=0
   np.save(xf,X);(xf.with_suffix('.conditions.json')).write_text(json.dumps(conds))
  best=None;choices=[]
  for alpha in [.01,.1,1.,10.,100.,1000.]:
   m=ObservedRidgeV12(alpha).fit(X[tr],y[tr]);loss=vloss(m.predict(X[va]));choices.append(dict(alpha=alpha,inner_NormMSE=loss))
   if best is None or loss<best[0]:best=(loss,m,alpha)
  m=best[1];dest=out/variant;dest.mkdir(exist_ok=True);pickle.dump(m,open(dest/'model.pkl','wb'));(dest/'selection.json').write_text(json.dumps(dict(candidates=choices,selected_alpha=best[2],train_conditions=[conds[i] for i in tr],validation_conditions=[conds[i] for i in va],test_fit_cells=0,ablation='Graph channel removed before feature recomputation AND retraining; static identity/cell embeddings retained' if 'without_' in variant else None),indent=2));p=m.predict(X[te])+t['ctrl'];finish(name,seed,variant,{conds[i]:v for i,v in zip(te,p)},dict(unsupported_targets=excluded,checkpoint=str(dest/'model.pkl'),output_space='mean log1p normalized RNA',selected_alpha=best[2]))
 # Pure signed propagation: only scale/depth selected on validation profiles.
 if not (B/'results'/name/str(seed)/'Agent-only/completed.json').exists():
  mat=enc.k562 if ctx=='K562' else enc.generic;col=np.array([GI.get(ensg(s),-1) for s in genes]);known=col>=0;best=None;choices=[]
  for depth in [1,2,3]:
   a=np.zeros_like(y)
   for i,r in enumerate(records):a[i,known]=propagate(mat,r['ensembl_target'].split(';'),activation(dataset),depth)[col[known]]
   weights=[1/max(np.mean(y[i,ix]**2),1e-15)/len(ix) for i,ix in zip(va,dix)];xy=sum(w*(a[i,ix]@y[i,ix]) for i,ix,w in zip(va,dix,weights));xx=sum(w*(a[i,ix]@a[i,ix]) for i,ix,w in zip(va,dix,weights));scale=float(np.clip(xy/xx,0,10)) if xx>0 else 0.;loss=vloss(a[va]*scale);choices.append(dict(depth=depth,scale=scale,inner_NormMSE=loss))
   if best is None or loss<best[0]:best=(loss,a*scale,depth,scale)
  finish(name,seed,'Agent-only',{conds[i]:best[1][i]+t['ctrl'] for i in te},dict(selected_depth=best[2],selected_scale=best[3],inner_candidates=choices,prior_output_gene_coverage=float(known.mean()),unknown_prior_output_effect=0,unsupported_targets=excluded,test_fit_cells=0))
 finish(name,seed,'No-change',{c:t['ctrl'] for c in roles['test']},dict(role='Unchanged-expression reference; NormMSE=1'))
if __name__=='__main__':
 import fcntl
 name,seed=sys.argv[1],int(sys.argv[2]);dest=B/'eperturb_fits'/name/str(seed);dest.mkdir(parents=True,exist_ok=True)
 with open(dest/'run.lock','a') as h:fcntl.flock(h,fcntl.LOCK_EX);run(name,seed)
