from pathlib import Path
import numpy as np
import pandas as pd
from itertools import product
W=Path(__file__).resolve().parent
A=W/'audit_final_20261211'
C=['chrom_hg38','start0_hg38','end0_hg38']
M=['DHS.RPM','H3K27ac.RPM','CTCF.RPM','H3K27me3.RPM','H3K4me1.RPM']
def read(p):return pd.read_csv(p,sep='\t',low_memory=False)
def save(d,p):d.to_csv(p,sep='\t',index=False)
f=read(W/'topk_v2_20261212/feature_inventory.tsv.gz')
dc=read(A/'dc_pairs.tsv.gz').set_index('pair_id')
cols=['design_file_type','element_location','element_category','selfPromoter','DistalPromoter_Gene','Positive_Control_selfPromoter']
anno=dc.loc[f.record_id,cols].reset_index(drop=True)
prof=read(W/'delivery_5_8/inference_profiles.tsv.gz')
splits=read(W/'topk_v2_20261212/extended_splits.tsv.gz')
gas=read(A/'gasperini_guide_region_measured_gene.tsv.gz')
gas['target_effect']=np.log2(gas['fold_change.transcript_remaining'].where(lambda x:x.gt(0)))
gas['source']='GSE120861'
gas['research_status']='external_candidate_provisional_coordinates'
external=read(W/'optimization_v1/expanded_external_predictions.tsv.gz')
expected=set(zip(external.region,external.gene_id_standard))
over=read(W/'sil/silencer_interval_overlap.tsv')
catalog=read(W/'optimization_v1/catalog.tsv.gz')
sym=catalog[~catalog.duplicated('gene_symbol',keep=False)].set_index('gene_symbol').gene_id
summary=[]
for part in ('pro','ins','sil'):
    dest=W/part/'prepared_v1'
    dest.mkdir(exist_ok=True)
    if part=='pro':
        mask=anno.design_file_type.isin(['tss_random','tss_pos'])
        x=f[mask].copy()
        x['promoter_relationship']=np.where(anno.loc[mask,'selfPromoter'].astype(str).str.lower().eq('true'),'self','other_or_unassigned')
        ext=gas[gas.site_type.eq('TSS')].copy()
    elif part=='ins':
        x=f[anno.element_category.eq('CTCF element')].copy()
        x['research_status']='development_CTCF_annotated'
        ext=gas.iloc[:0].copy()
    else:
        reg=f[C].astype(str).agg(':'.join,axis=1)
        x=f[f.cell_background.eq('K562')&reg.isin(over.loc[over.source.eq('DC-TAP held-out'),'region'])].copy()
        x['research_status']='exploratory_ReSE_overlap'
        ext=gas[gas.gRNA_group.isin(over.loc[over.source.eq('Gasperini external'),'region'])].copy()
        ext=ext[[k in expected for k in zip(ext.gRNA_group,ext.ENSG)]]
        ext['research_status']='external_ReSE_overlap_provisional_coordinates'
    x=x.merge(prof,on=['cell_background']+C,how='left',validate='many_to_one')
    center=(x[C[1]]+x[C[2]])/2
    x['distance_bp']=(x.record_id.map(dc.startTSS_hg38)-center).abs().fillna(x.distance_bp).abs()
    for radius in (50000,250000,1000000):
        column=f'nearby_genes_{radius}bp'
        for chrom,indices in x.groupby(C[0]).groups.items():
            tss=np.sort(catalog.loc[catalog.chrTSS_hg38.eq(chrom),'startTSS_hg38'].to_numpy())
            pos=center.loc[indices].to_numpy()
            x.loc[indices,column]=np.searchsorted(tss,pos+radius,side='right')-np.searchsorted(tss,pos-radius)
    sp=x[['record_id','locus_group']].merge(splits.drop(columns='locus_group'),on='record_id',validate='one_to_one')
    for c in sp.columns.difference(['record_id','locus_group']):
        assert sp[c].notna().all() and sp.groupby('locus_group')[c].nunique().max()==1
    save(sp,dest/'splits.tsv.gz')
    assert not x.duplicated(['cell_background']+C+['gene_id_standard']).any()
    save(x,dest/'model_pairs.tsv.gz')
    panels=x.groupby(['cell_background','split']+C).agg(measured_genes=('gene_id_standard','nunique'),locus_group=('locus_group','first')).reset_index()
    save(panels,dest/'panels.tsv.gz')
    if len(ext):
        ext=ext[~ext.outlier&~ext.outlier_list_member&np.isfinite(ext.target_effect)].copy()
        keep=['gRNA_group','ENSG','target_effect','label_status','research_status','source','coord_status','target_site.chr','target_site.start','target_site.stop']+C
        ext=ext[keep].drop_duplicates()
        bad=ext.duplicated(['gRNA_group','ENSG'],keep=False)
        save(ext[bad],dest/'external_conflicts.tsv.gz')
        ext=ext[~bad].rename(columns={'gRNA_group':'region_id','ENSG':'gene_id_standard'})
        save(ext,dest/'external_candidate_pairs.tsv.gz')
        print(part,'external',len(ext),ext.region_id.nunique())
    for (cell,split),g in panels.groupby(['cell_background','split']):
        summary.append(dict(part=part,cell=cell,split=split,regions=len(g),pairs=g.measured_genes.sum(),**{f'Top{k}':int(g.measured_genes.gt(k).sum()) for k in (1,3,5,20)}))
    for path in sorted((W/part).glob('GSE247234*diffexp*')):
        q=read(path).rename(columns={'gene':'gene_symbol','log2FoldChange':'target_effect'})
        q['gene_id_standard']=q.gene_symbol.map(sym)
        q['region_id']=path.name.split('_KO')[0]
        q['cell_background']='K562'
        q['research_status']='external_UCE_case_target_coordinates_pending'
        q['label_status']=np.select([q.padj.le(.05),q.padj.notna()],['detectable_effect','tested_not_significant'],default='unknown')
        save(q,dest/(q.region_id.iloc[0]+'_expression.tsv.gz'))
    if part=='ins':
        q=read(W/part/'GSE208085_K562_boundaryDeletion.txt.gz')
        gene=q.gene.str.split('|',expand=True)
        for region in ['LMO2-right','GATA1-left','BHLHE40-left']:
            columns=[c for c in q if region in c or 'contrl' in c]
            z=q[columns].assign(gene_id_standard=gene[0].str.split('.').str[0],gene_symbol=gene[1],region_id=region,cell_background='K562',research_status='external_boundary_case_coordinates_and_scale_pending')
            save(z,dest/f'{region}_replicates.tsv.gz')
s=pd.DataFrame(summary)
save(s,W/'element_preparation_summary.tsv')
print(s.to_string(index=False))
# Extract the same 512 bp composition and scGPT bank used for four-feature work.
r=Path('/cluster3/labData/rchen/ePerturb/data')
src=pd.concat([read(W/p/'prepared_v1/model_pairs.tsv.gz')[C+['gene_id_standard']] for p in ('pro','ins','sil')],ignore_index=True)
win=src.copy()
mid=((win[C[1]]+win[C[2]])//2).astype(int)
win[C[1]]=mid-256
win[C[2]]=mid+256
requested=src
src=win
code=(W/'run_three_routes_formal_v1.py').read_text()
exec(code[code.index('embfile='):code.index('def fit_mix')])
for part in ('pro','ins','sil'):
    dest=W/part/'prepared_v1'
    x=read(dest/'model_pairs.tsv.gz')
    middle=((x[C[1]]+x[C[2]])//2).astype(int)
    sk=list(zip(x[C[0]],middle-256,middle+256))
    g=x.gene_id_standard.astype(str).str.split('.').str[0]
    available=np.array([key in cache for key in sk])
    emb_ok=g.isin(em).to_numpy()
    np.savez_compressed(dest/'features.npz',record_id=x.record_id.to_numpy(dtype=str),
        distance_bp=x.distance_bp.to_numpy(),marks=x[M].to_numpy(),
        nearby_gene_counts=x[[f'nearby_genes_{n}bp' for n in (50000,250000,1000000)]].to_numpy(dtype=int),
        sequence=np.stack([cache.get(key,np.zeros(64)) for key in sk]),
        gene_embedding=np.stack([em.get(j,np.zeros(len(next(iter(em.values()))))) for j in g]),
        sequence_available=available,gene_embedding_available=emb_ok)
    print(part,'feature rows',len(x),'sequence',available.sum(),'embedding',emb_ok.sum(),'chromatin complete',x[M].notna().all(axis=1).sum())
