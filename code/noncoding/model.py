from pathlib import Path
import sys,json,argparse,joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge

P=Path(__file__).resolve().parent
W=P.parent
A=W/'audit_final_20261211'
V=W/'topk_v2_20261212'
C=['chrom_hg38','start0_hg38','end0_hg38']
M=['DHS.RPM','H3K27ac.RPM','CTCF.RPM','H3K27me3.RPM','H3K4me1.RPM']
def read(p): return pd.read_csv(p,sep='\t',low_memory=False)
def save(x,n): x.to_csv(P/n,sep='\t',index=False)
def matrix(d):
    t=np.log1p(d.distance_bp.abs().to_numpy())/10
    m=np.log1p(d[M].to_numpy())
    return np.column_stack([t,t*t,np.exp(-t*3),np.nan_to_num(m),np.nan_to_num(m)*t[:,None],np.isfinite(m).astype(float)])
def train(d):
    # Fit residual gene effects on training labels only; shrink sparse genes.
    reg=make_pipeline(StandardScaler(),Ridge(alpha=100)).fit(matrix(d),d.target_effect)
    e=d.assign(residual=d.target_effect-reg.predict(matrix(d))).groupby('gene_id_standard').residual.agg(['sum','count'])
    return reg,(e['sum']/(e['count']+30)).to_dict()
def predict(model,d):
    reg,g=model
    return reg.predict(matrix(d))+d.gene_id_standard.map(g).fillna(0).to_numpy()
def score(d,by):
    rows=[]
    for key,g in d.groupby(by):
        y=g.target_effect.to_numpy()
        for k in (1,3,5):
            if len(g)<=k:continue
            edge=np.sort(abs(y))[-k];truth=abs(y)>=edge
            if truth.sum()!=k:continue
            for col in ('distance','before','after'):
                if col!='distance' and col not in g:continue
                s=-g.distance_bp.abs().to_numpy() if col=='distance' else abs(g[col].to_numpy())
                th=np.sort(s)[-k]; above=s>th; tie=s==th
                hit=truth*(above+tie*((k-above.sum())/tie.sum()))
                rows.append(dict(region=str(key),category=g.element_class.iloc[0] if g.element_class.nunique()==1 else 'mixed',k=k,
                                 model=col,overlap=hit.sum()/k,n=len(g),random=k/len(g),
                                 direction=float(hit@(np.sign(y)==np.sign(g[col]))) if col!='distance' else np.nan))
    return pd.DataFrame(rows)
def prepare():
    f=read(V/'feature_inventory.tsv.gz')
    b=read(A/'benchmark_pairs.tsv.gz')
    dc=read(A/'dc_pairs.tsv.gz').set_index('pair_id').loc[f.record_id].reset_index()
    old=read(W/'three_routes_v1/aligned_inputs.tsv.gz').set_index('record_id')
    orig=old[M].reindex(f.record_id).reset_index(drop=True)
    # Require identical vectors for every available reference at cell + exact interval.
    keys=['cell_background']+C
    b=b.rename(columns={'CellType':'cell_background'})
    tab=b[keys+M].drop_duplicates()
    safe=tab.loc[~tab.duplicated(keys,keep=False)].dropna()
    safe=safe[np.isfinite(safe[M]).all(axis=1)&safe[M].ge(0).all(axis=1)]
    safe.to_csv(P/'profiles.tsv.gz',sep='\t',index=False)
    source=safe.set_index(keys)
    alt=f[keys].copy()
    alt[C]=dc[['resized_merged_targeting_'+k+'_hg38' for k in ('chr','start','end')]].to_numpy()
    def lookup(keysdf):return source.reindex(pd.MultiIndex.from_frame(keysdf)).reset_index(drop=True)
    exact=lookup(f[keys]); resized=lookup(alt)
    # Do not propagate disagreements between the two candidate windows.
    ambiguous=(exact.notna().all(axis=1)&resized.notna().all(axis=1)&exact.ne(resized).any(axis=1))
    fill=exact.combine_first(resized).mask(ambiguous,axis=0)
    new=orig.combine_first(fill)
    profiles=pd.concat([f[keys].join(new).dropna(),safe]).drop_duplicates()
    save(profiles.drop_duplicates(keys,keep=False),'inference_profiles.tsv.gz')
    save(f[keys+['gene_id_standard','target_effect','label_status']],'observations.tsv.gz')
    f['original_marks']=orig.notna().all(axis=1)
    f['shared_marks']=new.notna().all(axis=1)
    for j in M:f[j]=new[j]
    save(f[['record_id','cell_background','element_class','split','original_marks','shared_marks']],'coverage.tsv.gz')
    cat=dc[['gene_id','gene_symbol','chrTSS_hg38','startTSS_hg38']].dropna().drop_duplicates()
    cat=cat[~cat.duplicated('gene_id',keep=False)]
    save(cat,'gene_catalog.tsv')
    # Use the same TSS and center-distance definition at training and inference.
    assert dc.chrTSS_hg38.eq(f.chrom_hg38).all()
    catalog_distance=(dc.startTSS_hg38-(f.start0_hg38+f.end0_hg38)/2).abs()
    print('Pairs requiring author distance fallback:',catalog_distance.isna().sum())
    f['distance_bp']=catalog_distance.fillna(f.distance_bp).abs()
    assert np.isfinite(f.distance_bp).all()
    assignment=read(V/'extended_splits.tsv.gz').set_index('record_id')
    out=[];pred=[]
    for cell,g in f.groupby('cell_background'):
        for split in ['reference']+[str(i) for i in range(20261213,20261218)]:
            membership=g.record_id.map(assignment[split])
            tr=g[membership.eq('train')];te=g[membership.eq('test')].copy()
            for mode in ('before','after'):
                a=tr.copy();v=te.copy()
                if mode=='before':
                    a.loc[~a.original_marks,M]=np.nan;v.loc[~v.original_marks,M]=np.nan
                model=train(a);te[mode]=predict(model,v)
                if split=='reference' and mode=='after':joblib.dump(model,P/f'{cell}.joblib')
            assert tr.locus_group.isin(te.locus_group).sum()==0
            out.append(score(te,C).assign(cell=cell,split=split))
            pred.append(te[['record_id','target_effect','before','after']].assign(split=split,cell=cell))
    save(pd.concat(out),'internal_scores.tsv.gz');save(pd.concat(pred),'internal_predictions.tsv.gz')
    print('coverage',f[f.split.eq('test')].groupby('cell_background')[['original_marks','shared_marks']].sum())
def inference(cell,chrom,start,end):
    if start<0 or end<=start:raise ValueError('Input requires GRCh38 BED coordinates')
    catalog=read(P/'gene_catalog.tsv')
    catalog=catalog[catalog.chrTSS_hg38.eq(chrom)].copy()
    catalog['distance_bp']=(catalog.startTSS_hg38-(start+end)/2).abs()
    d=catalog[catalog.distance_bp<=1000000].rename(columns={'gene_id':'gene_id_standard'}).copy()
    t=read(P/'inference_profiles.tsv.gz')
    row=t[t.cell_background.eq(cell)&t[C[0]].eq(chrom)&t[C[1]].eq(start)&t[C[2]].eq(end)]
    for m in M:d[m]=row[m].iloc[0] if len(row) else np.nan
    if len(d):d['predicted_log2FC']=predict(joblib.load(P/f'{cell}.joblib'),d)
    else:d['predicted_log2FC']=pd.Series(dtype=float)
    d['direction']=np.sign(d.predicted_log2FC)
    d['rank']=abs(d.predicted_log2FC).rank(ascending=False,method='min')
    d['nearest_rank']=d.distance_bp.rank(method='min')
    d['regional_profile']=bool(len(row))
    d['evidence']='model prediction; gene TSS from DC-TAP catalog'
    obs=read(P/'observations.tsv.gz')
    matched=obs[obs.cell_background.eq(cell)&obs[C[0]].eq(chrom)&obs[C[1]].eq(start)&obs[C[2]].eq(end)]
    d=d.merge(matched[['gene_id_standard','target_effect','label_status']].rename(columns={'target_effect':'observed_DC_TAP_log2FC'}),on='gene_id_standard',how='left',validate='one_to_one')
    d['cell_background']=cell
    d[C[0]],d[C[1]],d[C[2]]=chrom,start,end
    return d.sort_values(['rank','gene_id_standard'])
def external():
    raw=read(A/'gasperini_guide_region_measured_gene.tsv.gz')
    catalog=read(P/'gene_catalog.tsv')
    guides=read(A/'all_available_guide_sequences.tsv.gz')
    trained=set(guides.loc[guides.study.eq('Ray2025_DC_TAP'),'guide_sequence'].dropna())
    comp=str.maketrans('ACGT','TGCA');trained|={s.translate(comp)[::-1] for s in list(trained)}
    bad=set(raw.loc[raw.guide_sequence.isin(trained)|raw.guide_sequence.isna(),'gRNA_group'])
    d=raw[~raw.gRNA_group.isin(bad)&~raw.outlier_list_member&~raw.outlier&
          raw.lift_status.eq('unique_endpoint_length')].drop_duplicates(['gRNA_group','ENSG']).copy()
    d=d[d.site_type.eq('DHS')].copy()
    regions=read(A/'dc_pairs.tsv.gz')
    keep=[]
    for c,g in d.groupby('chrom_hg38'):
        ref=regions[regions.chrom_hg38.eq(c)]
        centers=g.groupby('gRNA_group')[C[1:]].first()
        for name,(s,e) in centers.iterrows():
            if not ((ref.start0_hg38<e+2000)&(ref.end0_hg38>s-2000)).any():keep.append(name)
    d=d[d.gRNA_group.isin(keep)].merge(catalog,left_on='ENSG',right_on='gene_id',validate='many_to_one')
    d=d[d.chrTSS_hg38.eq(d.chrom_hg38)].copy()
    d['distance_bp']=(d.startTSS_hg38-(d.start0_hg38+d.end0_hg38)/2).abs()
    d=d[d.distance_bp.le(1000000)&d['fold_change.transcript_remaining'].gt(0)].copy()
    d['target_effect']=np.log2(d['fold_change.transcript_remaining'])
    d=d[np.isfinite(d.target_effect)].copy()
    d['gene_id_standard']=d.ENSG;d['element_class']='external_candidate'
    for m in M:d[m]=np.nan
    if len(d):
        d['after']=predict(joblib.load(P/'K562.joblib'),d)
        save(d[['gRNA_group','ENSG','distance_bp','target_effect','after']],'external_predictions.tsv.gz')
        result=score(d,['gRNA_group']);save(result,'external_scores.tsv')
        print('external',len(d),d.gRNA_group.nunique(),result.groupby(['model','k']).overlap.agg(['size','mean']) if len(result) else 'no eligible')
    else:print('No eligible external candidates')
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('command',choices=['build','external','predict'])
    parser.add_argument('--cell',choices=['K562','WTC11']);parser.add_argument('--chrom')
    parser.add_argument('--start',type=int);parser.add_argument('--end',type=int)
    args=parser.parse_args()
    if args.command=='build':prepare()
    elif args.command=='external':external()
    else:print(inference(args.cell,args.chrom,args.start,args.end).to_csv(sep='\t',index=False),end='')
