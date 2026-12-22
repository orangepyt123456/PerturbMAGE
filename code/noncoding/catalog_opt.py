from pathlib import Path
import sys,gzip,re
import pandas as pd
import numpy as np
import joblib
from optimize import scores,O,D,v
def build(path):
    records=[]
    with gzip.open(path,'rt') as fh:
        for row in fh:
            if row.startswith('#'):continue
            c,_,feature,a,b,_,strand,_,attrs=row.rstrip().split('\t')
            if feature!='gene' or c not in ['chr'+str(i) for i in range(1,23)]+['chrX','chrY']:continue
            attr=dict(re.findall(r'(\w+) "([^"]+)"',attrs))
            records.append((attr['gene_id'].split('.')[0],attr['gene_name'],c,int(a if strand=='+' else b)-1,'GENCODE_v29_gene_boundary'))
    d=pd.DataFrame(records,columns=['gene_id','gene_symbol','chrTSS_hg38','startTSS_hg38','tss_source'])
    d=d.drop_duplicates('gene_id',keep=False)
    old=v.read(D/'gene_catalog.tsv').assign(tss_source='DC_TAP')
    d=pd.concat([old,d[~d.gene_id.isin(old.gene_id)]],ignore_index=True)
    assert d.gene_id.is_unique
    d.to_csv(O/'catalog.tsv.gz',sep='\t',index=False)
    print(d.tss_source.value_counts())
def run(cell,chrom,start,end):
    if cell not in ['K562','WTC11'] or start<0 or end<=start:raise ValueError('Expected cell and GRCh38 BED interval')
    d=v.read(O/'catalog.tsv.gz')
    d=d[d.chrTSS_hg38.eq(chrom)].copy()
    d['distance_bp']=abs(d.startTSS_hg38-(start+end)/2)
    d=d[d.distance_bp.le(1e6)].rename(columns={'gene_id':'gene_id_standard'})
    t=v.read(D/'inference_profiles.tsv.gz')
    def match(t):return t[t.cell_background.eq(cell)&t[v.C[0]].eq(chrom)&t[v.C[1]].eq(start)&t[v.C[2]].eq(end)]
    t=match(t)
    for m in v.M:d[m]=t[m].iloc[0] if len(t) else np.nan
    models,name=joblib.load(O/f'{cell}.joblib')
    d['history_available']=d.gene_id_standard.isin(models['history'][1])
    d['ranking_method']=name
    d['rank_score']=scores(models,d)[name] if len(d) else np.nan
    d['predicted_log2FC']=v.predict(joblib.load(D/f'{cell}.joblib'),d) if len(d) else np.nan
    d['direction']=np.sign(d.predicted_log2FC)
    d['nearest_rank']=d.distance_bp.rank(method='min')
    d['rank']=d.rank_score.rank(ascending=False,method='min')
    d['cell_background']=cell
    for c,val in zip(v.C,(chrom,start,end)):d[c]=val
    obs=match(v.read(D/'observations.tsv.gz'))[['gene_id_standard','target_effect','label_status']]
    return d.merge(obs,on='gene_id_standard',how='left',validate='one_to_one').sort_values(['rank','gene_id_standard'])
if __name__=='__main__':
    if sys.argv[1]=='build': build(sys.argv[2])
    else:
        cell,chrom,start,end=sys.argv[1:]
        print(run(cell,chrom,int(start),int(end)).to_csv(index=False,sep='\t'),end='')
