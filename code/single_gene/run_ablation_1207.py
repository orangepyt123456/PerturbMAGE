"""Response-Agent channel ablations with calibration refit; separate scoring only."""
import sys,json,pickle,hashlib
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from full_stack_1207 import StrictStack,fit_and_predict
R=Path('/cluster3/labData/rchen/ePerturb');B=R/'data/processed/benchmarks/gene_1207'
def calibrate(P,Y,rows,panels):
 m=P.shape[1];H=np.zeros((m,m));f=np.zeros(m)
 for j,i in enumerate(rows):
  ix=np.asarray(panels[int(i)],int);p=P[j][:,ix].astype(float);y=Y[int(i),ix];w=1/(len(ix)*max(np.mean(y*y),1e-12));H+=w*(p@p.T);f+=w*(p@y)
 H/=len(rows);f/=len(rows);ref=np.zeros(m);ref[0]=1
 result=minimize(lambda w:float(w@H@w-2*f@w+1e-4*np.sum((w-ref)**2)),ref,jac=lambda w:2*H@w-2*f+2e-4*(w-ref),method='SLSQP',bounds=[(0,1)]*m,constraints={'type':'eq','fun':lambda w:w.sum()-1,'jac':lambda w:np.ones(m)},options={'maxiter':500,'ftol':1e-9});assert result.success,result.message;return result.x
def run(name,split_seed,training_seed,full_refit=False):
 p=B/'datasets'/name;out=B/'results'/name/str(split_seed)/str(training_seed);out.mkdir(parents=True,exist_ok=True);marker=out/('ablation_full_completed.json' if full_refit else 'ablation_completed.json')
 if marker.exists():return
 s=json.load(open(p/f'split_{split_seed}.json'));tr=np.array(s['train_idx']);va=np.array(s['val_idx']);te=np.array(s['test_idx']);query=np.r_[va,te];cs=json.load(open(p/'conditions.json'));genes=json.load(open(p/'gene_metadata.json'))['gene_names'];control=np.load(p/'control_mean.npy');X=np.load(p/'Xpost.npy');Y=np.load(p/f'Y_training_{split_seed}.npy');assert np.isnan(Y[va]).all() and np.isnan(Y[te]).all();panels={int(k):v for k,v in json.load(open(p/f'panels_training_{split_seed}.json')).items()};src=json.load(open(p/'feature_source.json'));channels=src['active_channels'];rr=np.load(p/'kernel_rows.npy');Ks=[np.load(Path(src['path'])/(c+'_kernel.npy'),mmap_mode='r')[np.ix_(rr,rr)] for c in channels];seed=split_seed*10+training_seed;ctx=StrictStack(X,Y,Ks,tr,panels,seed)
 def oof(context):
  oo=np.zeros((len(tr),len(context.Ks)+1,Y.shape[1]),np.float32);pos={int(i):j for j,i in enumerate(tr)}
  for repeat in range(2):
   for a,b in context.folds(tr,1601+repeat):oo[[pos[int(i)] for i in b]]+=context.raw(a,b)/2
  return oo
 raw=oof(ctx);P=ctx.raw(tr,query);w=calibrate(raw,Y,tr,panels);agent=np.einsum('ncg,c->ng',P,w);selection=[]
 def save(label,pred,params):
  dest=out/label;dest.mkdir(exist_ok=True)
  for rows,part,filename in [(va,pred[:len(va)],'validation_predictions.npz'),(te,pred[len(va):],'predictions_pretest.npz')]:np.savez_compressed(dest/filename,conditions=np.array([cs[i] for i in rows]),mean_logrna=part.astype(np.float32)+control,gene_names=np.array(genes))
  pickle.dump(params,open(dest/'model.pkl','wb'));inventory={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in [dest/'model.pkl',dest/'validation_predictions.npz',dest/'predictions_pretest.npz']};(dest/'prediction_freeze.json').write_text(json.dumps(dict(status='frozen_before_separate_scoring',sha256=inventory,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),indent=2));(dest/'completed.json').write_text(json.dumps(dict(status='predictions_ready_for_separate_scoring',development_reuse=True,test_RNA_in_fit=False,checkpoint=str(dest/'model.pkl'),prediction_freeze=str(dest/'prediction_freeze.json')),indent=2))
 save('No-change',np.zeros((len(query),Y.shape[1]),np.float32),dict(delta=0))
 fixed=[]
 for rows,filename in [(va,'validation_predictions.npz'),(te,'predictions_pretest.npz')]:
  qa=np.load(out/'Agent-only'/filename,allow_pickle=True);qp=np.load(out/'Post-only'/filename,allow_pickle=True);expected=[cs[i] for i in rows];assert qa['conditions'].astype(str).tolist()==expected and qp['conditions'].astype(str).tolist()==expected;assert qa['gene_names'].astype(str).tolist()==genes and qp['gene_names'].astype(str).tolist()==genes;fixed.append(.5*(qa['mean_logrna']+qp['mean_logrna'])-control)
 save('Fixed-50-50',np.r_[fixed[0],fixed[1]],dict(experts=['Agent-only','Post-only'],weights=[.5,.5],fitted=False))
 save('Train-mean',P[:,0],dict(training_mean=Y[tr].mean(0)))
 save('Agent-uniform',P[:,1:].mean(1),dict(channels=channels,weights='uniform graph experts only; Train-mean excluded'))
 scores=[]
 for j,c in enumerate(channels,1):
  loss=np.mean([np.mean((raw[k,j,np.asarray(panels[int(i)],int)]-Y[i,np.asarray(panels[int(i)],int)])**2)/max(np.mean(Y[i,np.asarray(panels[int(i)],int)]**2),1e-12) for k,i in enumerate(tr)]);scores.append(float(loss));save('Agent-single-'+c,P[:,j],dict(channel=c,training_OOF_nMSE=float(loss)))
 best=int(np.argmin(scores));save('Agent-single-selected',P[:,best+1],dict(channel=channels[best],selection='training OOF only',candidate_losses=scores))
 mu=X[tr].mean(0);sd=X[tr].std(0);sd[sd<1e-6]=1;E=(X-mu)/sd;E/=np.maximum(np.linalg.norm(E,axis=1,keepdims=True),1e-12);K0=(E@E.T).astype(np.float32);np.fill_diagonal(K0,0);nc=StrictStack(X,Y,[K0],tr,panels,seed);nraw=oof(nc);nw=calibrate(nraw,Y,tr,panels);save('No-graph',np.einsum('ncg,c->ng',nc.raw(tr,query),nw),dict(weights=nw,feature_mean=mu,feature_scale=sd,training_delta=Y[tr],training_rows=tr))
 groups={g:[j for j,c in enumerate(channels) if c.startswith(g+'_')] for g in ['ppi','pathway','tf','grn','fm','lit']}
 removals=[('channel-'+c,[j]) for j,c in enumerate(channels)]+[('group-'+g,ix) for g,ix in groups.items() if ix]
 for label,removed in removals:
  keep=[0]+[j+1 for j in range(len(channels)) if j not in removed];ww=calibrate(raw[:,keep],Y,tr,panels);included=['Train-mean']+[channels[j] for j in range(len(channels)) if j not in removed];save('Agent-without-'+label,np.einsum('ncg,c->ng',P[:,keep],ww),dict(channels=included,weights=ww,removed=[channels[j] for j in removed],calibration_refitted=True));selection.append(dict(removal=label,channels=included,weights=ww.tolist()))
  if full_refit:
   result=fit_and_predict(X,Y,tr,va,te,[k for j,k in enumerate(Ks) if j not in removed],panels,seed=seed);result['parameters']['channel_names']=included;pp=np.r_[result['validation']['Full'],result['blind']['Full']];save('Full-without-'+label,pp,result['parameters'])
 rng=np.random.default_rng(seed)
 for j in range(20):
  vp=rng.permutation(len(va));tp=rng.permutation(len(te));permuted=np.r_[agent[:len(va)][vp],agent[len(va):][tp]];save(f'Agent-query-label-shuffle-{j:02d}',permuted,dict(diagnostic_only=True,graph_recalibrated=False,validation_permutation=vp,test_metadata_permutation=tp))
 graph_rng=np.random.default_rng(seed+2300001)
 for j in range(20):
  perm=graph_rng.permutation(len(cs));label=f'Agent-graph-identity-shuffle-{j:02d}';dest=out/label
  if (dest/'completed.json').exists() and (dest/'prediction_freeze.json').exists():continue
  # One shared metadata permutation for rows AND columns in every channel.
  # Roles, RNA responses and train-only DEGs retain their original identities.
  shuffled=[K[np.ix_(perm,perm)] for K in Ks];gc=StrictStack(X,Y,shuffled,tr,panels,seed);shraw=oof(gc);gw=calibrate(shraw,Y,tr,panels);pred=np.einsum('ncg,c->ng',gc.raw(tr,query),gw);save(label,pred,dict(graph_metadata_permutation=perm,channels=['Train-mean']+channels,weights=gw,channel_calibration_refitted=True,roles_and_RNA_not_permuted=True,training_rows=tr));print('GRAPH_SHUFFLE_DONE',name,split_seed,training_seed,j,flush=True)
 (out/'ablation_selection.json').write_text(json.dumps(selection,indent=2));files=list(out.glob('*/prediction_freeze.json'));freeze={str(f.relative_to(out)):hashlib.sha256(f.read_bytes()).hexdigest() for f in files};(out/'ablation_prediction_freeze.json').write_text(json.dumps(dict(status='frozen_before_separate_scoring',sha256=freeze),indent=2));marker.write_text(json.dumps(dict(status='passed',full_channel_ablations_refitted=full_refit,development_reuse=True,test_RNA_access=False),indent=2));print('ABLATION_1207_DONE',name,split_seed,training_seed,flush=True)
if __name__=='__main__':run(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),'--full-refit-ablation' in sys.argv)
