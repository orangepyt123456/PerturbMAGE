from pathlib import Path
from itertools import product
import json
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import Ridge
from sklearn.neighbors import KNeighborsRegressor

w=Path('/cluster2/huanglab/hluo/PerturbMAGE')
r=Path('/cluster3/labData/rchen/ePerturb/data')
o=w/'three_routes_formal_v1'
o.mkdir(exist_ok=True)
marks=['DHS.RPM','H3K27ac.RPM','CTCF.RPM','H3K27me3.RPM','H3K4me1.RPM']
src=pd.read_csv(w/'three_routes_v1/aligned_inputs.tsv.gz',sep='\t',low_memory=False)
old=pd.read_csv(w/'baselines_v1_20261212/test_predictions.tsv.gz',sep='\t')
embfile=r/'processed/priors/k562_v1/fm_embeddings/gene_v1/fm_scgpt_token_v1.npz'
with np.load(embfile,allow_pickle=True) as f:
 em={str(g).split('.')[0]:e for g,e in zip(f['ensembl_id'],f['embedding']) if np.isfinite(e).all()}
fa=r/'ref/hg38.fa'
index={v[0]:tuple(map(int,v[1:5])) for v in (x.split() for x in Path(str(fa)+'.fai').read_text().splitlines())}
kmers=[''.join(k) for k in product('ACGT',repeat=3)]
cache={}
with fa.open('rb') as fh:
 for c,s,e in src[['chrom_hg38','start0_hg38','end0_hg38']].drop_duplicates().itertuples(index=False,name=None):
  s,e=int(s),int(e)
  if c not in index:continue
  size,offset,width,stride=index[c]
  if not 0<=s<e<=size:continue
  start=offset+s//width*stride+s%width
  end=offset+(e-1)//width*stride+(e-1)%width+1
  fh.seek(start)
  seq=fh.read(end-start).replace(b'\n',b'').replace(b'\r',b'').decode().upper()
  if len(seq)!=e-s:raise ValueError('FASTA index mismatch')
  counts=dict.fromkeys(kmers,0)
  for j in range(len(seq)-2):
   k=seq[j:j+3]
   if k in counts:counts[k]+=1
  if sum(counts.values()):cache[c,s,e]=np.array(list(counts.values()))/sum(counts.values())

def fit_mix(x,y):
 k=x.shape[1]
 fit=minimize(lambda a:np.mean((x@a-y)**2),np.full(k,1/k),bounds=[(0,1)]*k,constraints={'type':'eq','fun':lambda a:a.sum()-1},method='SLSQP',options={'ftol':1e-12})
 if not fit.success:raise RuntimeError(fit.message)
 return fit.x

metrics=[];coverage=[];pred=[];params={};joined=[]
for cell,d in src[src.cell_background.isin(['K562','WTC11'])].groupby('cell_background'):
 d=d.copy()
 d['region_key']=list(zip(d.chrom_hg38,d.start0_hg38,d.end0_hg38))
 d['gene_key']=d.gene_id_standard.astype(str).str.split('.').str[0]
 d['region_available']=d.region_key.isin(cache)
 d['gene_available']=d.gene_key.isin(em)
 d['joint']=d.region_available & d.gene_available
 for split,n in d.groupby('split'):
  total=(old[(old.model=='zero')&(old.cell_background==cell)].shape[0] if split=='test' else {'K562':{'train':5283,'validation':1080},'WTC11':{'train':4500,'validation':971}}[cell][split])
  coverage.append(dict(cell=cell,split=split,total=total,epigenetic=len(n),region_in_epigenetic=int(n.region_available.sum()),gene_in_epigenetic=int(n.gene_available.sum()),joint=int(n.joint.sum())))
 d=d[d.joint].reset_index(drop=True)
 assert d.groupby('locus_group').split.nunique().max()==1
 joined.append(d[['record_id','cell_background','split','locus_group','feature_mapping','target_effect','distance_bp']+marks])
 x=np.log1p(d[['distance_bp']+marks].abs().to_numpy())
 z=np.stack([np.r_[cache[k],em[g]] for k,g in zip(d.region_key,d.gene_key)])
 y=d.target_effect.to_numpy()
 tr,va,te=[np.flatnonzero(d.split.eq(s)) for s in ('train','validation','test')]
 groups=d.locus_group.to_numpy()
 oof=np.empty((len(tr),x.shape[1]))
 av=[];at=[]
 for j in range(x.shape[1]):
  xx=x[:,j:j+1]
  for a,b in GroupKFold(5).split(tr,groups=groups[tr]):
   m=KNeighborsRegressor(n_neighbors=25,weights='uniform').fit(xx[tr[a]],y[tr[a]])
   oof[b,j]=m.predict(xx[tr[b]])
  m=KNeighborsRegressor(n_neighbors=25,weights='uniform').fit(xx[tr],y[tr])
  av.append(m.predict(xx[va]));at.append(m.predict(xx[te]))
 aweight=fit_mix(oof,y[tr])
 av,at=np.array(av).T,np.array(at).T
 post=make_pipeline(StandardScaler(),Ridge(alpha=100)).fit(z[tr],y[tr])
 blend=fit_mix(np.column_stack([av@aweight,post.predict(z[va])]),y[va])
 post_test=post.predict(z[te])
 methods={'Agent':at@aweight,'Post':post_test,'Full':np.column_stack([at@aweight,post_test])@blend,
          'mean_same_train':np.full(len(te),y[tr].mean())}
 for name,xx in [('distance_same_train',x[:,:1]),('distance_epigenetic_ridge',x)]:
  methods[name]=make_pipeline(StandardScaler(),Ridge(alpha=1)).fit(xx[tr],y[tr]).predict(xx[te])
 for name,g in old[old.cell_background.eq(cell)].groupby('model'):
  methods['prior_'+name]=g.set_index('record_id').loc[d.iloc[te].record_id,'prediction'].to_numpy()
 for name,p in methods.items():
  mse=np.mean((y[te]-p)**2)
  metrics.append(dict(cell=cell,model=name,n=len(te),loci=len(set(groups[te])),MAE=np.mean(abs(y[te]-p)),MSE=mse,nMSE=mse/np.mean(y[te]**2)))
  pred.append(d.iloc[te][['record_id','cell_background','locus_group','target_effect']].assign(model=name,prediction=p))
 params[cell]={'agent_weights':dict(zip(['distance']+marks,aweight.tolist())),'full_weights':dict(zip(['Agent','Post'],blend.tolist())),'post_alpha':100}
for name,data in [('metrics',metrics),('coverage',coverage)]:
 pd.DataFrame(data).to_csv(o/(name+'.tsv'),sep='\t',index=False)
pd.concat(pred).to_csv(o/'predictions.tsv.gz',sep='\t',index=False)
pd.concat(joined).to_csv(o/'model_rows.tsv.gz',sep='\t',index=False)
(o/'weights.json').write_text(json.dumps(params,indent=2))
print(pd.DataFrame(coverage).to_string(index=False))
print(pd.DataFrame(metrics).to_string(index=False))
print(json.dumps(params))
