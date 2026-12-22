from pathlib import Path
import sys,json
import numpy as np,pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.model_selection import GroupKFold
from scipy.optimize import minimize_scalar
W=Path(__file__).resolve().parents[2];O=Path(__file__).resolve().parent
sys.path.insert(0,str(W/'optimization_v1'))
from optimize import table
d=pd.read_csv(W/'pro/prepared_v1/model_pairs.tsv.gz',sep='\t')
sp=pd.read_csv(W/'pro/prepared_v1/splits.tsv.gz',sep='\t').set_index('record_id')
z=np.load(W/'pro/prepared_v1/features.npz')
assert np.array_equal(z['record_id'],d.record_id.to_numpy())
d['region']=d[['chrom_hg38','start0_hg38','end0_hg38']].astype(str).agg(':'.join,axis=1)
dist=np.log1p(z['distance_bp']).reshape(-1,1)
seq=z['sequence'];gene=z['gene_embedding'];joint=np.c_[seq,gene]
available=z['sequence_available']&z['gene_embedding_available']
metrics=[]; preds=[]; ranks=[]; params=[]
for cell in ('K562','WTC11'):
 for split in ['reference']+[str(x) for x in range(20261213,20261218)]:
  membership=d.record_id.map(sp[split])
  tr,va,te=[np.flatnonzero(d.cell_background.eq(cell)&membership.eq(s)&available) for s in ['train','validation','test']]
  assert not set(d.locus_group.iloc[tr])&set(d.locus_group.iloc[te])
  y=d.target_effect.to_numpy()
  # Agent v1 distance channel; five marks have zero promoter coverage.
  agent=KNeighborsRegressor(n_neighbors=25).fit(dist[tr],y[tr])
  av,at=agent.predict(dist[va]),agent.predict(dist[te])
  models={}
  for name,x,alpha in [('Post',joint,100),('Post_sequence',seq,100),('Post_gene',gene,100),('distance_Ridge',dist,1)]:
   m=make_pipeline(StandardScaler(),Ridge(alpha=alpha)).fit(x[tr],y[tr])
   models[name]=(m.predict(x[va]),m.predict(x[te]))
  w=minimize_scalar(lambda t:np.mean((t*av+(1-t)*models['Post'][0]-y[va])**2),bounds=(0,1),method='bounded').x
  models['Agent']=(av,at)
  models['Full']=(w*av+(1-w)*models['Post'][0],w*at+(1-w)*models['Post'][1])
  models['zero']=(np.zeros(len(va)),np.zeros(len(te)))
  models['train_mean']=(np.full(len(va),y[tr].mean()),np.full(len(te),y[tr].mean()))
  winner=min(['Agent','Post'],key=lambda n:np.mean((models[n][0]-y[va])**2))
  p=d.iloc[te][['record_id','region','gene_id_standard','target_effect','locus_group','promoter_relationship']].copy()
  for name,(vp,tp) in models.items():
   mse=np.mean((tp-y[te])**2)
   metrics.append(dict(cell=cell,split=split,model=name,n=len(te),loci=d.locus_group.iloc[te].nunique(),MSE=mse,MAE=np.mean(abs(tp-y[te])),nMSE=mse/np.mean(y[te]**2),validation_MSE=np.mean((vp-y[va])**2)))
   p[name]=tp
  p['nearest']=-dist[te,0]
  s=p[[*models,'nearest']].abs()
  s['nearest']=p.nearest
  results=table(p,s,['within_region','within_gene'])
  ranks.append(results.assign(cell=cell,split=split))
  preds.append(p.assign(cell=cell,split=split))
  params.append(dict(cell=cell,split=split,Agent_weight=w,Post_weight=1-w,validation_best_branch=winner))
pd.DataFrame(metrics).to_csv(O/'metrics.tsv',sep='\t',index=False)
pd.concat(preds).to_csv(O/'predictions.tsv.gz',sep='\t',index=False)
pd.concat(ranks).to_csv(O/'ranking_panel_scores.tsv.gz',sep='\t',index=False)
pd.DataFrame(params).to_csv(O/'weights.tsv',sep='\t',index=False)
print(pd.DataFrame(metrics).query("split == 'reference'").to_string(index=False))
print(pd.concat(ranks).groupby(['cell','split','axis','k','method']).hit.agg(['size','mean']).query("k == 1 and axis == 'within_region'").to_string())
