import pathlib,json,joblib
import numpy as np
from scipy import sparse
R=pathlib.Path('/cluster2/huanglab/hluo/PerturbMAGE/gene_supplement')
q=np.load(R/'data/condition_means.npz');cond=q['conditions'].astype(str);genes=q['gene_names'].astype(str);ci={c:i for i,c in enumerate(cond)}
maximum=0.;checked=0;native=0;coverage={}
for p in ['random','combination']:
 for s in [120701,120702,120703]:
  roles=json.loads((R/'splits'/f'{p}_{s}.json').read_text())['roles'];test={c for c,r in roles.items() if r=='test'}
  for t in [1,2,3]:
   tag=f'{p}_{s}_{t}';m=joblib.load(R/'models'/tag/'model.joblib');z=np.load(R/'predictions'/f'{tag}.npz')
   assert set(z['conditions'])==test and np.array_equal(z['genes'],genes)
   tr=np.array([ci[c] for c in m['train_conditions']]);te=np.array([ci[c] for c in z['conditions']]);K=m['kernels'];y=m['train_delta'];cw=m['channel_weights']
   pp=[]
   for i in te:
    sim=np.maximum(K[:,i,tr],0).copy()
    if sim.shape!=(len(cw)-1,len(tr)):sim=sim.T
    if len(tr)>16:
     top=np.argpartition(sim,-16,axis=1)[:,-16:];mask=np.zeros_like(sim,dtype=bool);np.put_along_axis(mask,top,True,axis=1);sim[~mask]=0
    w=sim.astype(float)**2;den=w.sum(1);w=np.divide(w,den[:,None],out=np.zeros_like(w),where=den[:,None]>1e-12);a=w@y;a[den<=1e-12]=y.mean(0)
    pp.append(cw@np.vstack([y.mean(0),a]))
   pa=np.stack(pp);pm=m['post'];x=np.load(R/'data/priors.npz')['post'][te]
   po=(((x-pm['mu'])/pm['sd']-pm['zm'])@pm['z'].T)@pm['dual']+pm['ym'] 
   fw=m['full_agent_weight'];pf=fw*pa+(1-fw)*po
   for key,v in [('Agent',pa),('Post',po),('Full',pf)]:
    err=float(np.max(np.abs(z[key]-v)));maximum=max(maximum,err);assert err<2e-6,(tag,key,err)
   checked+=1
   for model in ['GEARS','Scouter','biolord']:
    mark=R/'models'/f'{model}_{tag}'/'completed.json';f=R/'predictions'/f'{model}_{tag}.npz'
    assert mark.exists() and f.exists(),(model,tag)
    a=np.load(f);assert set(a['conditions'])<=test and np.array_equal(a['genes'],genes) and np.isfinite(a['delta']).all()
    assert a['delta'].shape==(len(a['conditions']),len(genes))
    coverage.setdefault(model,[]).append([len(a['conditions']),len(test)]);native+=1
result=dict(own_models_replayed=checked,max_absolute_float32_error=maximum,native_prediction_files_checked=native,native_coverage=coverage,notes='Native checkpoint existence checked separately; native predictions checked for shape, finiteness and role membership. No perturbation ties are resolved by fixed gene order for Jaccard.')
(R/'metrics/verification.json').write_text(json.dumps(result,indent=2))
print('VERIFIED',checked,native,maximum)
