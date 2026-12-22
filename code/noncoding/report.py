from pathlib import Path
import pandas as pd
import numpy as np
p=Path(__file__).resolve().parent
q=pd.read_csv(p/'internal_scores.tsv.gz',sep='\t')
def agg(x,keys):
 return x.groupby(keys).overlap.agg(['size','mean']).reset_index()
allm=agg(q,['cell','split','model','k'])
allm.to_csv(p/'internal_metrics.tsv',sep='\t',index=False)
classes=agg(q,['cell','split','category','model','k'])
classes.to_csv(p/'element_metrics.tsv',sep='\t',index=False)
print(allm[allm.split.eq('reference')].pivot(index=['cell','k'],columns='model',values='mean').round(4))
print(allm[allm.split.ne('reference')].groupby(['cell','k','model'])['mean'].mean().unstack().round(4))
print(classes[classes.split.eq('reference')&classes.k.eq(1)].pivot(index=['cell','category','size'],columns='model',values='mean').round(4))
ext=pd.read_csv(p/'external_scores.tsv',sep='\t')
ep=pd.read_csv(p/'external_predictions.tsv.gz',sep='\t')
print('External pairs and multi-candidate regions',len(ep),ep.gRNA_group.nunique())
for k,g in ext.groupby('k'):
 a=g.pivot(index='region',columns='model',values='overlap')
 delta=(a.after-a.distance).to_numpy()
 rng=np.random.default_rng(20261212)
 ci=np.quantile(rng.choice(delta,(3000,len(delta))).mean(axis=1),[.025,.975])
 print(k,len(a),a.after.mean(),a.distance.mean(),delta.mean(),ci)
for cell in ['K562','WTC11']:
 e=pd.read_csv(p/f'example_{cell}.tsv',sep='\t')
 assert e['rank'].is_monotonic_increasing and np.isfinite(e.predicted_log2FC).all()
 print('CLI verified',cell,len(e))
