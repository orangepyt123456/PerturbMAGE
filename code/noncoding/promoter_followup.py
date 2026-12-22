from pathlib import Path
import sys,joblib
import pandas as pd,numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import Ridge
W=Path(__file__).resolve().parents[2];O=Path(__file__).resolve().parent
sys.path.insert(0,str(W/'optimization_v1'))
from optimize import table
P=W/'pro/prepared_v1'
d=pd.read_csv(P/'model_pairs.tsv.gz',sep='\t')
sp=pd.read_csv(P/'splits.tsv.gz',sep='\t').set_index('record_id')
z=np.load(P/'features.npz')
cols=['chrom_hg38','start0_hg38','end0_hg38']
d['region']=d[cols].astype(str).agg(':'.join,axis=1)
assert np.array_equal(z['record_id'],d.record_id.to_numpy())
dist=np.log1p(z['distance_bp']).reshape(-1,1)
blocks=[dist,z['sequence'],z['gene_embedding'],np.log1p(z['nearby_gene_counts'])]
a=z['sequence_available']&z['gene_embedding_available']
out=[]; rank=[]; pred=[]
for cell in ['K562','WTC11']:
 for split in sp.columns.difference(['locus_group']):
  s=d.record_id.map(sp[split])
  tr,va,te=[np.flatnonzero(d.cell_background.eq(cell)&s.eq(k)&a) for k in ('train','validation','test')]
  groups=[set(d.locus_group.iloc[j]) for j in (tr,va,te)]
  assert not any(groups[i]&groups[j] for i,j in [(0,1),(0,2),(1,2)])
  y=d.target_effect.to_numpy()
  model_scores={}
  for label,ix in [('combined',(0,1,2,3)),('no_sequence',(0,2,3)),('no_gene_embedding',(0,1,3)),('no_density',(0,1,2)),('distance_only',(0,))]:
   x=np.column_stack([blocks[i] for i in ix])
   fits=[make_pipeline(StandardScaler(),Ridge(alpha=alpha)).fit(x[tr],y[tr]) for alpha in (1,10,100,1000)]
   best=min(fits,key=lambda m:np.mean((m.predict(x[va])-y[va])**2))
   p=best.predict(x[te]);model_scores[label]=p
   out.append(dict(cell=cell,split=split,method=label,n=len(te),MSE=np.mean((p-y[te])**2),alpha=best[-1].alpha))
   path=O/f'{cell}_{split}_{label}.joblib'
   joblib.dump(dict(model=best,blocks=ix,train_ids=d.record_id.iloc[tr].tolist()),path)
   assert np.allclose(joblib.load(path)['model'].predict(x[te]),p)
  df=d.iloc[te].copy()
  df['nearest']=-dist[te,0]
  for label,p in model_scores.items():df[label]=p
  s=df[list(model_scores)].abs().assign(nearest=df.nearest)
  rank.append(table(df,s,['within_region']).assign(cell=cell,split=split))
  pred.append(df[['record_id','region','gene_id_standard','target_effect','nearest']+list(model_scores)].assign(cell=cell,split=split))
pd.DataFrame(out).to_csv(O/'metrics.tsv',sep='\t',index=False)
pd.concat(rank).to_csv(O/'topk.tsv.gz',sep='\t',index=False)
pd.concat(pred).to_csv(O/'predictions.tsv.gz',sep='\t',index=False)
print(pd.DataFrame(out).groupby(['cell','method']).MSE.mean().to_string())
x=pd.read_csv(P/'external_candidate_pairs.tsv.gz',sep='\t')
cat=pd.read_csv(W/'optimization_v1/catalog.tsv.gz',sep='\t')
cat=cat.rename(columns={'gene_id':'gene_id_standard'})
x=x.merge(cat,on='gene_id_standard',validate='many_to_one')
x=x[x.chrom_hg38.eq(x.chrTSS_hg38)&x.start0_hg38.notna()&np.isfinite(x.target_effect)].copy()
x['distance_bp']=(x.startTSS_hg38-(x.start0_hg38+x.end0_hg38)/2).abs()
regions=d[d.cell_background.eq('K562')][cols].drop_duplicates()
bad=set()
for (c,s,e),g in x.groupby(cols):
 hits=regions[regions.chrom_hg38.eq(c)]
 if ((hits.start0_hg38<e+2000)&(hits.end0_hg38>s-2000)).any():bad.update(g.region_id)
x=x[~x.region_id.isin(bad)&x.distance_bp.le(1e6)].copy()
x['region']=x.region_id
x['target_effect']=x.target_effect.astype(float)
b=joblib.load(W/'pro/models/K562_reference.joblib')
xx=np.log1p(x.distance_bp.to_numpy()).reshape(-1,1)
s=pd.DataFrame({'nearest':-x.distance_bp,'Agent':abs(b['agent'].predict(xx)),'distance_ridge':abs(b['distance_ridge'].predict(xx))},index=x.index)
ex=table(x,s,['within_region'])
ex.to_csv(O/'gasperini_provisional_topk.tsv',sep='\t',index=False)
x.join(s).to_csv(O/'gasperini_provisional_predictions.tsv.gz',sep='\t',index=False)
print('External provisional',len(x),x.region_id.nunique(),'excluded overlapping groups',len(bad))
print(ex.groupby(['k','method']).hit.agg(['size','mean']).to_string())
