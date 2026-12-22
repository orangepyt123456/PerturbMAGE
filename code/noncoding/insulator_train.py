from pathlib import Path
import sys,joblib
import numpy as np,pandas as pd
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from scipy.optimize import minimize
O=Path(__file__).resolve().parent;W=O.parents[1]
sys.path.insert(0,str(W/'optimization_v1'))
from optimize import table
P=W/'ins/prepared_v1'
d=pd.read_csv(P/'model_pairs.tsv.gz',sep='\t')
sp=pd.read_csv(P/'splits.tsv.gz',sep='\t').set_index('record_id')
with np.load(P/'features.npz') as z:
 assert np.array_equal(z['record_id'],d.record_id.to_numpy())
 dist=np.log1p(z['distance_bp']).reshape(-1,1)
 marks=np.log1p(z['marks'])
 seq=np.c_[z['sequence'],z['sequence_available']]
 emb=np.c_[z['gene_embedding'],z['gene_embedding_available']]
 gene=np.c_[emb,np.log1p(z['nearby_gene_counts'])]
d['region']=d[['chrom_hg38','start0_hg38','end0_hg38']].astype(str).agg(':'.join,axis=1)
y=d.target_effect.to_numpy()
def mix(x,y):
 k=x.shape[1]
 fit=minimize(lambda weights:np.mean((x@weights-y)**2),np.full(k,1/k),
    bounds=[(0,1)]*k,constraints=[{'type':'eq','fun':lambda w:w.sum()-1}],method='SLSQP',options={'ftol':1e-12})
 if not fit.success:raise RuntimeError(fit.message)
 return fit.x
m=[];r=[];p=[];weights=[]
for cell in ['K562','WTC11']:
 for split in sp.columns.difference(['locus_group']):
  s=d.record_id.map(sp[split])
  tr,va,te=[np.flatnonzero(d.cell_background.eq(cell)&s.eq(k)) for k in ['train','validation','test']]
  assert set(s.unique())=={'train','validation','test'}
  assert d.assign(s=s).groupby('locus_group').s.nunique().max()==1
  channel=np.c_[dist,marks]
  fitted=[];oof=np.empty((len(tr),6))
  for j in range(6):
   col=channel[:,j:j+1]
   for a,b in GroupKFold(5).split(tr,groups=d.locus_group.iloc[tr]):
    use=tr[a][np.isfinite(col[tr[a],0])]
    oof[b,j]=y[tr[a]].mean()
    known=b[np.isfinite(col[tr[b],0])]
    if len(use)>=25 and len(known):
     oof[known,j]=KNeighborsRegressor(n_neighbors=25).fit(col[use],y[use]).predict(col[tr[known]])
   use=tr[np.isfinite(col[tr,0])]
   fitted.append(KNeighborsRegressor(n_neighbors=25).fit(col[use],y[use]) if len(use)>=25 else None)
  aw=mix(oof,y[tr])
  def agent(ii, estimators, weights, fallback):
   pred=np.full((len(ii),6),fallback)
   for j,f in enumerate(estimators):
    known=np.isfinite(channel[ii,j])
    if f is not None and known.any():pred[known,j]=f.predict(channel[ii[known],j:j+1])
   return pred@weights
  av=agent(va,fitted,aw,y[tr].mean())
  post_x=np.c_[seq,emb]
  post=make_pipeline(StandardScaler(),Ridge(alpha=100)).fit(post_x[tr],y[tr])
  blend=mix(np.c_[av,post.predict(post_x[va])],y[va])
  med=np.nanmedian(marks[tr],axis=0);med=np.nan_to_num(med)
  epi=np.c_[np.where(np.isfinite(marks),marks,med),np.isfinite(marks)]
  blocks=[dist,epi,seq,gene]
  variants={'four':(0,1,2,3),'no_distance':(1,2,3),'no_epigenetic':(0,2,3),'no_sequence':(0,1,3),'no_gene':(0,1,2),'distance_ridge':(0,)}
  estimators={}
  for name,ix in variants.items():
   x=np.column_stack([blocks[i] for i in ix])
   candidates=[make_pipeline(StandardScaler(),Ridge(alpha=i)).fit(x[tr],y[tr]) for i in (1,10,100,1000)]
   estimators[name]=(ix,min(candidates,key=lambda f:np.mean((f.predict(x[va])-y[va])**2)))
  def forecast(bundle):
   a=agent(te,bundle['agent'],bundle['agent_weights'],bundle['mean'])
   test_marks=marks[te]
   test_epi=np.c_[np.where(np.isfinite(test_marks),test_marks,bundle['mark_median']),np.isfinite(test_marks)]
   test_blocks=[dist[te],test_epi,seq[te],gene[te]]
   b=bundle['post'].predict(post_x[te])
   out={'Agent':a,'Post':b,'Full':np.c_[a,b]@bundle['blend'],'zero':np.zeros(len(te)),'mean':np.full(len(te),bundle['mean'])}
   for name,(ix,fit) in bundle['ridge'].items():
    out[name]=fit.predict(np.column_stack([test_blocks[i] for i in ix]))
   return out
  bundle=dict(agent=fitted,agent_weights=aw,post=post,blend=blend,ridge=estimators,mark_median=med,mean=y[tr].mean(),train_ids=d.record_id.iloc[tr].tolist(),validation_ids=d.record_id.iloc[va].tolist())
  path=O/f'{cell}_{split}.joblib'
  original=forecast(bundle)
  joblib.dump(bundle,path)
  preds=forecast(joblib.load(path))
  assert all(np.allclose(preds[n],v,atol=1e-12) for n,v in original.items())
  test=d.iloc[te].copy()
  for n,v in preds.items():
   m.append((cell,split,n,len(te),np.mean((v-y[te])**2),np.mean(abs(v-y[te]))))
   test[n]=v
  test['nearest']=-dist[te,0]
  rank_scores=pd.DataFrame({n:abs(v) for n,v in preds.items()},index=test.index).assign(nearest=test.nearest)
  r.append(table(test,rank_scores,['within_region','within_gene']).assign(cell=cell,split=split))
  p.append(test[['record_id','locus_group','region','gene_id_standard','target_effect','label_status','nearest']+list(preds)].assign(cell=cell,split=split))
  weights.append([cell,split,*aw,*blend])
pd.DataFrame(m,columns=['cell','split','model','n','mse','mae']).to_csv(O/'metrics.tsv',sep='\t',index=False)
pd.concat(r).to_csv(O/'ranking.tsv.gz',sep='\t',index=False)
pd.concat(p).to_csv(O/'predictions.tsv.gz',sep='\t',index=False)
pd.DataFrame(weights,columns=['cell','split','distance','DHS','H3K27ac','CTCF','H3K27me3','H3K4me1','Agent','Post']).to_csv(O/'weights.tsv',sep='\t',index=False)
