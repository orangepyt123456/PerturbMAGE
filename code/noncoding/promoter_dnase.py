from pathlib import Path
import sys,joblib
import numpy as np,pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
O=Path(__file__).resolve().parent; W=O.parents[1]
sys.path.insert(0,str(W/'optimization_v1'))
from optimize import table
d=pd.read_csv(W/'pro/prepared_v1/model_pairs.tsv.gz',sep='\t')
sp=pd.read_csv(W/'pro/prepared_v1/splits.tsv.gz',sep='\t').set_index('record_id')
z=np.load(W/'pro/prepared_v1/features.npz')
assert np.array_equal(z['record_id'],d.record_id.to_numpy())
peaks=pd.read_csv(O/'GSM9552232_ENCFF210PLI_peaks_GRCh38.bed.gz',sep='\t')
groups={c:(g.start.to_numpy(),g.end.to_numpy(),g.max_density.to_numpy()) for c,g in peaks.groupby('#chr')}
def annotate(a):
 rows=[]
 for c,s,e in a[['chrom_hg38','start0_hg38','end0_hg38']].itertuples(index=False,name=None):
  lo,hi,value=groups.get(c,(np.array([]),)*3)
  hits=(lo<e)&(hi>s)
  rows.append((hits.sum(),value[hits].max() if hits.any() else 0))
 return np.asarray(rows)
ac=annotate(d)
d['region']=d[['chrom_hg38','start0_hg38','end0_hg38']].astype(str).agg(':'.join,axis=1)
d['DHS_peaks']=np.where(d.cell_background.eq('K562'),ac[:,0],np.nan)
d['DHS_peak_max_density']=np.where(d.cell_background.eq('K562'),ac[:,1],np.nan)
d[['record_id','DHS_peaks','DHS_peak_max_density']].to_csv(O/'dnase_alignment.tsv',sep='\t',index=False)
distance=np.log1p(z['distance_bp']).reshape(-1,1)
def feats(dist,ac):
 return np.c_[dist,np.log1p(ac),dist*np.log1p(ac[:,1:2])]
acc=feats(distance,ac)
full=np.c_[acc,z['sequence'],z['gene_embedding'],np.log1p(z['nearby_gene_counts'])]
base=np.c_[distance,z['sequence'],z['gene_embedding'],np.log1p(z['nearby_gene_counts'])]
runs=[]; ranks=[]
for split in sp.columns.difference(['locus_group']):
 s=d.record_id.map(sp[split])
 tr,va,te=[np.flatnonzero(d.cell_background.eq('K562')&s.eq(k)&z['sequence_available']&z['gene_embedding_available']) for k in ['train','validation','test']]
 y=d.target_effect.to_numpy()
 p={}
 for name,x in [('distance',distance),('distance_dnase',acc),('combined',base),('combined_dnase',full)]:
  fits=[make_pipeline(StandardScaler(),Ridge(alpha=i)).fit(x[tr],y[tr]) for i in (1,10,100,1000)]
  fit=min(fits,key=lambda f:np.mean((f.predict(x[va])-y[va])**2))
  path=O/f'K562_{split}_{name}.joblib'
  joblib.dump(dict(model=fit,feature_set=name,training_ids=d.record_id.iloc[tr].tolist()),path)
  pred=joblib.load(path)['model'].predict(x[te])
  assert np.allclose(pred,fit.predict(x[te]))
  runs.append(dict(split=split,method=name,n=len(te),mse=np.mean((pred-y[te])**2)))
  p[name]=abs(pred)
 t=d.iloc[te]
 ranks.append(table(t,pd.DataFrame(p,index=t.index),['within_region']).assign(split=split))
pd.DataFrame(runs).to_csv(O/'dnase_metrics.tsv',sep='\t',index=False)
pd.concat(ranks).to_csv(O/'dnase_rank_scores.tsv.gz',sep='\t',index=False)
print('K562 pairs',d.cell_background.eq('K562').sum(),'with peak overlap',d.DHS_peaks.gt(0).sum())
print(pd.DataFrame(runs).groupby('method').mse.mean())
