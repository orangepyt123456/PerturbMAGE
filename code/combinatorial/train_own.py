import json,pathlib,time,sys,joblib
import numpy as np
from scipy.optimize import minimize
from scipy.linalg import cho_factor,cho_solve
R=pathlib.Path('/cluster2/huanglab/hluo/PerturbMAGE/gene_supplement')
protocol=sys.argv[1]; split=int(sys.argv[2]); seed=int(sys.argv[3]); start=time.monotonic()
q=np.load(R/'data/condition_means.npz'); cond=q['conditions'].astype(str); genes=q['gene_names'].astype(str)
z=np.load(R/'data/priors.npz');K=z['kernels'];X=z['post'].astype(float);channels=z['channels'].astype(str).tolist()
ci={c:i for i,c in enumerate(cond)};gi={g:i for i,g in enumerate(genes)}
role=json.loads((R/'splits'/f'{protocol}_{split}.json').read_text())['roles']
tr=np.array([ci[c] for c,r in role.items() if r=='train']);va=np.array([ci[c] for c,r in role.items() if r=='validation']);te=np.array([ci[c] for c,r in role.items() if r=='test'])
assert not set(tr)&set(va) and not set(tr)&set(te) and not set(va)&set(te)
ctrl=q['mean_logrna'][ci['ctrl']].astype(float);Y=np.full(q['mean_logrna'].shape,np.nan);Y[tr]=q['mean_logrna'][tr]-ctrl;Y[va]=q['mean_logrna'][va]-ctrl
def panel(i,y):
 skip={gi[g] for g in str(cond[i]).split('_') if g in gi}
 return np.array([j for j in np.argsort(-abs(y),kind='stable')[:20] if j not in skip])
def folds(rows,salt):
 a=np.random.default_rng(split*100+seed*10+salt).permutation(rows)
 return [(np.array([i for i in rows if i not in set(b)]),b) for b in np.array_split(a,3)]
def raw(fit,query,panels=None):
 yy=Y[fit];assert np.isfinite(yy).all()
 vals=[]
 for j,i in enumerate(query):
  ix=panels[j] if panels is not None else np.arange(yy.shape[1]);y=yy[:,ix]
  sim=np.maximum(K[:,i,fit],0).copy()
  if sim.shape!=(len(channels),len(fit)):sim=sim.T
  if len(fit)>16:
   top=np.argpartition(sim,-16,axis=1)[:,-16:];mask=np.zeros_like(sim,dtype=bool);np.put_along_axis(mask,top,True,axis=1);sim[~mask]=0
  w=sim.astype(float)**2;den=w.sum(1);w=np.divide(w,den[:,None],out=np.zeros_like(w),where=den[:,None]>1e-12)
  p=w@y;p[den<=1e-12]=y.mean(0);vals.append(np.vstack([y.mean(0),p]))
 return vals
def fit_channels(rows,salt):
 m=len(channels)+1;H=np.zeros((m,m));f=np.zeros(m)
 for a,b in folds(rows,salt):
  panels=[panel(i,Y[i]) for i in b]
  for i,ix,p in zip(b,panels,raw(a,b,panels)):
   y=Y[i,ix];w=1/(len(ix)*max(np.mean(y*y),1e-12));H+=w*(p@p.T);f+=w*(p@y)
 H/=len(rows);f/=len(rows);ref=np.zeros(m);ref[0]=1
 res=minimize(lambda w:w@H@w-2*f@w+1e-4*np.sum((w-ref)**2),ref,jac=lambda w:2*H@w-2*f+2e-4*(w-ref),bounds=[(0,1)]*m,constraints={'type':'eq','fun':lambda w:w.sum()-1,'jac':lambda w:np.ones(m)},method='SLSQP',options={'maxiter':500,'ftol':1e-10})
 assert res.success,res.message
 return res.x
def fit_post(rows,alpha):
 x=X[rows];mu=x.mean(0);sd=x.std(0);sd[sd<1e-8]=1;z=(x-mu)/sd;zm=z.mean(0);z-=zm
 ym=Y[rows].mean(0);yc=Y[rows]-ym
 dual=cho_solve(cho_factor(z@z.T+alpha*np.eye(len(rows)),check_finite=False),yc,check_finite=False)
 return dict(mu=mu,sd=sd,zm=zm,z=z,dual=dual,ym=ym,alpha=alpha)
def post(m,query):return (((X[query]-m['mu'])/m['sd']-m['zm'])@m['z'].T)@m['dual']+m['ym']
def losses(p,rows):
 return np.mean([np.mean((p[j,panel(i,Y[i])]-Y[i,panel(i,Y[i])])**2)/max(np.mean(Y[i,panel(i,Y[i])]**2),1e-12) for j,i in enumerate(rows)])
alphas=[.01,.1,1.,10.,100.,1000.]
def select_post(rows,salt):
 scores=np.zeros(len(alphas))
 for a,b in folds(rows,salt):
  for j,alpha in enumerate(alphas):scores[j]+=len(b)*losses(post(fit_post(a,alpha),b),b)
 alpha=alphas[int(np.argmin(scores))]
 return fit_post(rows,alpha), (scores/len(rows)).tolist()
# Outer OOF expert predictions; each expert is calibrated within its outer training fold.
num=0.;den=0.;oof=[]
for fold,(a,b) in enumerate(folds(tr,31)):
 cw=fit_channels(a,100+fold);pm,_=select_post(a,200+fold)
 ar=np.stack([cw@p for p in raw(a,b)]);po=post(pm,b)
 for j,i in enumerate(b):
  ix=panel(i,Y[i]); y=Y[i,ix];d=ar[j,ix]-po[j,ix];base=y-po[j,ix];w=1/(len(ix)*max(np.mean(y*y),1e-12))
  num+=w*(d@base);den+=w*(d@d)
 oof.extend(cond[b].tolist())
aw=float(np.clip(num/max(den,1e-12),0,1))
cw=fit_channels(tr,300);pm,cv=select_post(tr,400)
def agent(query):return np.stack([cw@p for p in raw(tr,query)])
at=agent(te);pt=post(pm,te);ym=Y[tr].mean(0)
pred={'Agent':at,'Post':pt,'Full':aw*at+(1-aw)*pt,'No_perturb':np.zeros_like(at),'Train_mean':np.broadcast_to(ym,at.shape).copy()}
single={str(cond[i]):Y[i] for i in tr if '_' not in str(cond[i])}
pred['Additive']=np.stack([sum((single.get(g,ym) for g in str(cond[i]).split('_')),np.zeros_like(ym)) for i in te])
tag=f'{protocol}_{split}_{seed}';out=R/'models'/tag;out.mkdir(exist_ok=True)
joblib.dump(dict(train_conditions=cond[tr],train_delta=Y[tr],kernels=K,conditions=cond,channel_names=channels,channel_weights=cw,post=pm,full_agent_weight=aw,control=ctrl,genes=genes,config=dict(protocol=protocol,split=split,seed=seed)),out/'model.joblib',compress=3)
np.savez_compressed(R/'predictions'/f'{tag}.npz',conditions=cond[te],genes=genes,**{k:v.astype(np.float32) for k,v in pred.items()})
(out/'configuration.json').write_text(json.dumps(dict(protocol=protocol,split=split,seed=seed,alpha=pm['alpha'],post_training_cv_scores=cv,full_agent_weight=aw,channel_weights=dict(zip(['mean']+channels,cw.tolist())),full_weight_source='nested training OOF only',outer_oof_conditions=oof,seconds_fit_predict=time.monotonic()-start,test_labels_used=False),indent=2))
import csv
records=[]
for j,i in enumerate(te):
 y=q['mean_logrna'][i].astype(float)-ctrl;ix=panel(i,y);true=set(ix)
 for method,p in pred.items():
  v=p[j];top=set(panel(i,v))
  def corr(a,b):return float(np.corrcoef(a,b)[0,1]) if np.std(a)>1e-12 and np.std(b)>1e-12 else float('nan')
  records.append(dict(condition=str(cond[i]),unseen=role and sum(g not in set(g for k in tr for g in str(cond[k]).split('_')) for g in str(cond[i]).split('_')),method=method,nMSE=float(np.mean((v[ix]-y[ix])**2)/max(np.mean(y[ix]**2),1e-12)),pearson=corr(v,y),de20_pearson=corr(v[ix],y[ix]),jaccard=len(top&true)/max(len(top|true),1)))
with open(R/'metrics'/f'{tag}.tsv','w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(records[0]),delimiter='\t');w.writeheader();w.writerows(records)
print('NESTED_OWN_DONE',tag,'seconds',round(time.monotonic()-start,2),'alpha',pm['alpha'],'agent_weight',aw,flush=True)
