import pathlib,json,csv,sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=pathlib.Path('/cluster2/huanglab/hluo/PerturbMAGE/gene_supplement')
q=np.load(R/'data/condition_means.npz');cond=q['conditions'].astype(str);genes=q['gene_names'].astype(str);Y=q['mean_logrna'].astype(float);ci={c:i for i,c in enumerate(cond)};gi={g:i for i,g in enumerate(genes)};ctrl=Y[ci['ctrl']]
def corr(a,b):
 return float(np.corrcoef(a,b)[0,1]) if np.std(a)>1e-12 and np.std(b)>1e-12 else float('nan')
def panel(c,v):
 selfids={gi[g] for g in c.split('_') if g in gi}
 return [j for j in np.argsort(-abs(v),kind='stable')[:20] if j not in selfids][:20]
records=[];coverage=[]
for protocol in ['random','combination']:
 for split in [120701,120702,120703]:
  role=json.loads((R/'splits'/f'{protocol}_{split}.json').read_text())
  test=set(role['test_unseen'])
  for seed in [1,2,3]:
   tag=f'{protocol}_{split}_{seed}';f=R/'predictions'/f'{tag}.npz'
   if not f.exists():continue
   z=np.load(f);assert np.array_equal(z['genes'],genes); pred={k:(z['conditions'].astype(str).tolist(),z[k]) for k in z.files if k not in ['genes','conditions']}
   for model in ['GEARS','Scouter','biolord']:
    f=R/'predictions'/f'{model}_{tag}.npz'
    if f.exists():
     z=np.load(f);assert np.array_equal(z['genes'],genes);pred[model]=(z['conditions'].astype(str).tolist(),z['delta'])
   required={'GEARS','Scouter','biolord'}
   if not required <= set(pred):
    coverage.append(dict(protocol=protocol,split=split,seed=seed,method='INCOMPLETE:'+','.join(sorted(required-set(pred))),n_available=0,n_test=len(test),n_common=0))
    continue
   common=set.intersection(test,*[set(cs) for cs,p in pred.values()])
   for method,(cs,p) in pred.items():
    assert set(cs)<=test
    coverage.append(dict(protocol=protocol,split=split,seed=seed,method=method,n_available=len(cs),n_test=len(test),n_common=len(common)))
    for c,v in zip(cs,p):
     y=Y[ci[c]]-ctrl;ix=panel(c,y);top=set(panel(c,v));truth=set(ix)
     records.append(dict(protocol=protocol,split=split,seed=seed,condition=c,unseen=role['test_unseen'][c],method=method,common=c in common,nMSE=float(np.mean((v[ix]-y[ix])**2)/max(np.mean(y[ix]**2),1e-12)),MSE=float(np.mean((v[ix]-y[ix])**2)),pearson=corr(v,y),de20_pearson=corr(v[ix],y[ix]),jaccard=len(top&truth)/len(top|truth)))
def write(path,rows):
 if not rows:return
 with path.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]),delimiter='\t');w.writeheader();w.writerows(rows)
write(R/'metrics/all_condition_metrics.tsv',records);write(R/'metrics/coverage.tsv',coverage)
if not records:
 print('No complete native comparison runs yet',flush=True);sys.exit(0)
groups={}
for r in records:
 if not r['common']:continue
 key=(r['protocol'],r['unseen'],r['method'],r['split'],r['seed'])
 groups.setdefault(key,[]).append(r)
runs=[]
for (p,u,m,s,t),rr in groups.items():
 runs.append(dict(protocol=p,unseen=u,method=m,split=s,seed=t,n=len(rr),**{k:float(np.nanmean([v[k] for v in rr])) for k in ['nMSE','MSE','pearson','de20_pearson','jaccard']}))
write(R/'metrics/common_run_metrics.tsv',runs)
summ=[]
for p,u,m in sorted(set((r['protocol'],r['unseen'],r['method']) for r in runs)):
 rr=[r for r in runs if (r['protocol'],r['unseen'],r['method'])==(p,u,m)]
 out=dict(protocol=p,unseen=u,method=m,n_runs=len(rr),n_splits=len(set(r['split'] for r in rr)))
 for k in ['nMSE','MSE','pearson','de20_pearson','jaccard']:
  vals=[np.nanmean([r[k] for r in rr if r['split']==s]) for s in sorted(set(r['split'] for r in rr))]
  out[k]=float(np.nanmean(vals)) if np.isfinite(vals).any() else float('nan')
  out[k+'_sd']=float(np.nanstd(vals,ddof=1)) if len(vals)>1 and np.isfinite(vals).all() else float('nan')
 summ.append(out)
write(R/'metrics/summary.tsv',summ)
order=['No_perturb','Train_mean','Additive','Agent','Post','Full','GEARS','Scouter','biolord']
colors=['#929aa3','#a6aeb7','#777777','#3276a8','#d48c42','#187e75','#9a65ac','#ca638b','#6e83ba']
for p,u,label in [('random',0,'Random split'),('combination',0,'0 unseen of 2'),('combination',1,'1 unseen of 2'),('combination',2,'2 unseen of 2')]:
 fig,axes=plt.subplots(1,2,figsize=(10,4.8),sharey=True,gridspec_kw={'wspace':.12})
 rr={r['method']:r for r in summ if (r['protocol'],r['unseen'])==(p,u)}
 present=[m for m in order if m in rr]
 for j,m in enumerate(present):
  r=rr[m];color=colors[order.index(m)]
  for ax,k in zip(axes,['nMSE','jaccard']):
   sd=r[k+'_sd'];ax.errorbar(r[k],j,xerr=sd if np.isfinite(sd) else 0,fmt='o',color=color,capsize=3,markersize=6)
 for ax,title in zip(axes,['DE20 nonself nMSE','Top-20 Jaccard']):
  ax.set_title(title);ax.grid(axis='x',alpha=.2);ax.set_axisbelow(True)
 axes[0].set_yticks(range(len(present)),present);axes[0].invert_yaxis()
 fig.suptitle('Norman K562 · '+label);fig.text(.5,.015,'Points: mean across splits; bars: SD of split means. Common covered conditions.',ha='center',fontsize=8)
 fig.subplots_adjust(bottom=.13,top=.87,left=.15,right=.97)
 for ext in ['png','pdf']:fig.savefig(R/'figures'/f'benchmark_{p}_{u}.{ext}',dpi=300,bbox_inches='tight')
 plt.close(fig)
print('EVALUATED',len(records),'rows',len(runs),'method runs',flush=True)
