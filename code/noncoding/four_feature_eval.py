from pathlib import Path
from itertools import product
import sys,json
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error
P=Path(__file__).resolve().parent
sys.path.insert(0,str(P.parent/'optimization_v1'))
from optimize import v,table
W=P.parent
C=v.C
old=v.read(W/'optimization_v1/rank_scores.tsv.gz')
f=v.read(v.V/'feature_inventory.tsv.gz')
dc=v.read(v.A/'dc_pairs.tsv.gz').set_index('pair_id')
f['distance_bp']=(f.record_id.map(dc.startTSS_hg38)-(f[C[1]]+f[C[2]])/2).abs().fillna(f.distance_bp).abs()
f=f.merge(v.read(W/'delivery_5_8/inference_profiles.tsv.gz'),on=['cell_background']+C,how='left',validate='many_to_one')
f['region']=f[C].astype(str).agg(':'.join,axis=1)
external=v.read(W/'optimization_v1/expanded_external_predictions.tsv.gz')
anchors=v.read(v.A/'gasperini_regions_original_and_lifted.tsv.gz')
external=external.merge(anchors[['gRNA_group']+C],left_on='region',right_on='gRNA_group',validate='many_to_one')
for m in v.M:external[m]=np.nan
external['distance_bp']=external['nearest'].abs()
external_start=len(f)
d=pd.concat([f,external],ignore_index=True)
data=Path('/cluster3/labData/rchen/ePerturb/data')
src=d
r=data
code=(W/'run_three_routes_formal_v1.py').read_text()
# Uniform 512 bp windows make sequence feature dimensions comparable across assays.
windows=d[C].copy()
mid=((windows[C[1]]+windows[C[2]])//2).astype(int)
windows[C[1]]=mid-256
windows[C[2]]=mid+256
src=windows
exec(code[code.index('embfile='):code.index('def fit_mix')])
emb_size=len(next(iter(em.values())))
gene=d.gene_id_standard.astype(str).str.split('.').str[0]
emb=np.stack([em.get(g,np.zeros(emb_size)) for g in gene])
seq=np.stack([cache.get(k,np.zeros(64)) for k in windows.itertuples(index=False,name=None)])
epi=d[v.M].to_numpy()
t=np.log1p(d.distance_bp.abs().to_numpy())/10
catalog=v.read(W/'optimization_v1/catalog.tsv.gz')
density=np.zeros((len(d),3))
for chrom,g in d.groupby(C[0]):
    ts=np.sort(catalog.loc[catalog.chrTSS_hg38.eq(chrom),'startTSS_hg38'].to_numpy())
    for j, radius in enumerate([50000,250000,1000000]):
        center=mid.iloc[g.index].to_numpy()
        density[g.index,j]=np.searchsorted(ts,center+radius)-np.searchsorted(ts,center-radius)
raw=[np.column_stack([t,t*t,np.exp(-3*t)]),
     np.column_stack([np.nan_to_num(np.log1p(epi)),np.nan_to_num(np.log1p(epi))*t[:,None],np.isfinite(epi)]),
     np.column_stack([seq,seq.sum(axis=1)>0]),
     np.column_stack([emb,gene.isin(em),np.log1p(density)])]
names=['distance','chromatin','DNA','nearby_gene']
splits=v.read(v.V/'extended_splits.tsv.gz').set_index('record_id')
out=[];weights=[];pred=[]
for cell in ('K562','WTC11'):
 for split in ['reference']+[str(i) for i in range(20261213,20261218)]:
    a=d.record_id.map(splits[split])
    ix=[np.flatnonzero(d.cell_background.eq(cell)&a.eq(s)) for s in ('train','validation','test')]
    tr,va,te=ix
    assert len(set(d.locus_group.iloc[tr])&set(d.locus_group.iloc[te]))==0
    y=d.target_effect.abs().to_numpy()
    # Preserve the old predictor as a paired comparator.
    before=old[old.cell.eq(cell)&old.split.eq(split)].set_index('record_id').selected
    old_ix=d.record_id.map(before).to_numpy()
    use_external=cell=='K562' and split=='reference'
    ex=np.arange(external_start,len(d)) if use_external else np.array([],dtype=int)
    pools=np.r_[tr,va,te,ex]
    blocks=[]
    for x in raw:
        scaler=StandardScaler().fit(x[tr])
        blocks.append(np.clip(scaler.transform(x[pools]),-8,8)/np.sqrt(x.shape[1]))
    n=len(tr); j=len(va); k=len(te)
    scores={}; ext_scores={}
    for drop in [-1,0,1,2,3]:
        label='full_four' if drop==-1 else 'without_'+names[drop]
        best=None
        for w in [(.25,.25,.25,.25),(.55,.15,.15,.15),(.15,.55,.15,.15),(.15,.15,.55,.15),(.15,.15,.15,.55),(.45,.15,.05,.35)]:
            w=np.array(w)
            if drop>=0:w[drop]=0
            w=w/w.sum()
            mat=np.column_stack([x*np.sqrt(value) for x,value in zip(blocks,w) if value])
            for alpha in (1,10,100):
                model=Ridge(alpha=alpha).fit(mat[:n],y[tr])
                pv=model.predict(mat[n:n+j])
                val=pd.DataFrame({'temp':pv},index=d.index[va])
                rank=table(d.iloc[va],val,['within_region'])
                k1=rank[rank.k.eq(1)].hit.mean()
                candidate=(k1,-mean_squared_error(y[va],pv),w,alpha,model,mat)
                if best is None or candidate[:2]>best[:2]:
                    best=candidate
        hit,_,w,alpha,model,mat=best
        pr=model.predict(mat[n+j:])
        scores[label]=pr[:k]
        if use_external:ext_scores[label]=pr[k:]
        weights.append(dict(cell=cell,split=split,model=label,validation_top1=hit,alpha=alpha,**dict(zip(names,w))))
    scores.update(nearest=-d.distance_bp.iloc[te].to_numpy(),prior=old_ix[te])
    runs=[(split,te,scores)]
    if use_external:
        ext_scores.update(nearest=external.nearest.to_numpy(),prior=external.selected.to_numpy())
        runs.append(('external',ex,ext_scores))
    for run,ii,ss in runs:
        frame=d.iloc[ii]
        ss=pd.DataFrame(ss,index=frame.index)
        assert np.isfinite(ss.to_numpy()).all()
        result=table(frame,ss,['within_region','within_gene'])
        out.append(result.assign(cell=cell,split=run))
        pred.append(frame[['record_id','region','gene_id_standard','target_effect']].join(ss).assign(cell=cell,split=run))
        if run=='external':
            hits=[]
            for region,g in frame[['region','target_effect']].join(ss).groupby('region'):
                if len(g)<50:continue
                y=g.target_effect.abs()
                truth=y.rank(ascending=False,method='max').le(20)
                if truth.sum()!=20:continue
                for name in ss:
                    rank=g[name].rank(ascending=False,method='min')-1
                    end=g[name].rank(ascending=False,method='max')
                    q=((20-rank)/(end-rank)).clip(0,1)
                    hits.append((region,name,len(g),(q*truth).sum()))
            h=pd.DataFrame(hits,columns=['region','method','n','hits'])
            h.to_csv(P/'external_top20.tsv',sep='\t',index=False)
            print(h.groupby('method').hits.agg(['size','mean']).round(4).to_string(),flush=True)
    print(cell,split,flush=True)
o=pd.concat(out)
o.to_csv(P/'panel_scores.tsv.gz',sep='\t',index=False)
pd.concat(pred).to_csv(P/'predictions.tsv.gz',sep='\t',index=False)
pd.DataFrame(weights).to_csv(P/'weights.tsv',sep='\t',index=False)
m=o.groupby(['cell','split','axis','k','method']).hit.agg(['size','mean']).reset_index()
m.to_csv(P/'metrics.tsv',sep='\t',index=False)
m['period']=m.split.where(m.split.isin(['reference','external']),'five_splits')
print(m[m.k.eq(1)].pivot_table(index=['cell','period','axis'],columns='method',values='mean').round(4).to_string())
