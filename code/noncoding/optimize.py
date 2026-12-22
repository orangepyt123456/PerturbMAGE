from pathlib import Path
import sys,json,joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
O=Path(__file__).resolve().parent
D=O.parent/'delivery_5_8'
sys.path.insert(0,str(D))
import model as v
methods=['nearest','history','distance_reg','distance_history','regional','full','magnitude','mag_history','mag_distance_history','mag_regional']
def fit(d):
    y=d.target_effect.to_numpy()
    models={}
    for name in methods[1:]:
        X=v.matrix(d)
        if name in ('history','mag_history'): X=np.zeros((len(d),1))
        elif name.startswith('distance') or name=='mag_distance_history': X=X[:,:3]
        target=abs(y) if name.startswith('mag') else y
        reg=make_pipeline(StandardScaler(),Ridge(alpha=100)).fit(X,target)
        errors=pd.DataFrame({'gene':d.gene_id_standard,'res':target-reg.predict(X)})
        stats=errors.groupby('gene').res.agg(['sum','count'])
        bias=(stats['sum']/(stats['count']+30)).to_dict() if name in ['history','distance_history','full','magnitude','mag_history','mag_distance_history'] else {}
        models[name]=(reg,bias)
    return models
def scores(models,d):
    x=v.matrix(d);scores={'nearest':-abs(d.distance_bp.to_numpy())}
    for name,(reg,bias) in models.items():
        X=np.zeros((len(d),1)) if name in ('history','mag_history') else x[:,:3] if name.startswith('distance') or name=='mag_distance_history' else x
        pred=reg.predict(X)+d.gene_id_standard.map(bias).fillna(0).to_numpy()
        scores[name]=pred if name.startswith('mag') else abs(pred)
    return pd.DataFrame(scores,index=d.index)
def evaluate(d,s,axis):
    groups=d['region'] if axis=='within_region' else d.gene_id_standard
    y=d.target_effect.abs()
    n=y.groupby(groups).transform('size')
    yr=y.groupby(groups).rank(ascending=False,method='max')
    for k in (1,3,5):
        eligible=(n>k)&yr.le(k).groupby(groups).transform('sum').eq(k)
        if not eligible.any():continue
        for name in s:
            vals=s[name]
            upper=vals.groupby(groups).rank(ascending=False,method='min')-1
            lower=vals.groupby(groups).rank(ascending=False,method='max')
            sel=((k-upper)/(lower-upper)).clip(0,1)
            hit=(sel*yr.le(k))[eligible].groupby(groups[eligible]).sum()/k
            for g,val in hit.items():yield (axis,k,name,g,val)
def table(d,s,axes):
    return pd.DataFrame((r for ax in axes for r in evaluate(d,s,ax)),columns=['axis','k','method','panel','hit'])
def run():
    f=v.read(v.V/'feature_inventory.tsv.gz')
    dc=v.read(v.A/'dc_pairs.tsv.gz').set_index('pair_id').loc[f.record_id].reset_index()
    f['distance_bp']=(dc.startTSS_hg38-(f.start0_hg38+f.end0_hg38)/2).abs().fillna(f.distance_bp).abs()
    f=f.merge(v.read(D/'inference_profiles.tsv.gz'),on=['cell_background']+v.C,how='left',validate='many_to_one')
    f['region']=f[v.C].astype(str).agg(':'.join,axis=1)
    sp=v.read(v.V/'extended_splits.tsv.gz').set_index('record_id')
    results=[]; choices=[]; predictions=[]
    for cell,g in f.groupby('cell_background'):
        for split in ['reference']+[str(i) for i in range(20261213,20261218)]:
            a=g.record_id.map(sp[split])
            assert a.notna().all() and g.assign(a=a).groupby('locus_group').a.nunique().max()==1
            tr,va,te=[g[a.eq(k)] for k in ('train','validation','test')]
            models=fit(tr)
            val=table(va,scores(models,va),['within_region'])
            ranking=val[val.k.eq(1)].groupby('method').hit.mean()
            winner=max(methods,key=lambda m:ranking[m])
            choices.append(dict(cell=cell,split=split,winner=winner,**ranking.to_dict()))
            s=scores(models,te);s['selected']=s[winner]
            results.append(table(te,s,['within_region','within_gene']).assign(cell=cell,split=split))
            predictions.append(te[['record_id','region','gene_id_standard','target_effect']].join(s).assign(cell=cell,split=split))
            if split=='reference':
                joblib.dump((models,winner),O/f'{cell}.joblib')
    e=v.read(D/'external_predictions.tsv.gz').rename(columns={'ENSG':'gene_id_standard','gRNA_group':'region'})
    for col in v.M:e[col]=np.nan
    models,winner=joblib.load(O/'K562.joblib')
    s=scores(models,e);s['selected']=s[winner]
    results.append(table(e,s,['within_region','within_gene']).assign(cell='K562',split='external'))
    predictions.append(e[['region','gene_id_standard','target_effect']].join(s).assign(cell='K562',split='external'))
    out=pd.concat(results)
    for name,data in [('panel_scores.tsv.gz',out),('rank_scores.tsv.gz',pd.concat(predictions)),('selection.tsv',pd.DataFrame(choices))]:
        data.to_csv(O/name,sep='\t',index=False)
    means=out.groupby(['cell','split','axis','k','method']).hit.agg(['size','mean']).reset_index()
    means.to_csv(O/'metrics.tsv',sep='\t',index=False)
    means['period']=means.split.where(means.split.isin(['reference','external']),'five_splits')
    print(means[means.k.eq(1)].pivot_table(index=['cell','period','axis'],columns='method',values='mean').round(4).to_string())
    print(pd.DataFrame(choices)[['cell','split','winner']].to_string(index=False))
    print(means[(means.split=='external') & means.method.isin(['selected','nearest'])].to_string(index=False))
if __name__=='__main__':
    if len(sys.argv)==1:run()
    else:
        cell,chrom,start,end=sys.argv[1:]
        d=v.inference(cell,chrom,int(start),int(end))
        models,winner=joblib.load(O/f'{cell}.joblib')
        d['ranking_method']=winner
        d['ranking_score']=scores(models,d)[winner] if len(d) else np.nan
        d['rank']=d.ranking_score.rank(ascending=False,method='min')
        print(d.sort_values('rank').to_csv(sep='\t',index=False),end='')
