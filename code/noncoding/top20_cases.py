from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import hypergeom
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
P=Path(__file__).resolve().parent
W=P.parent
def read(path):return pd.read_csv(path,sep='\t',low_memory=False)
def save(data,name):data.to_csv(P/name,sep='\t',index=False)
f=read(W/'topk_v2_20261212/feature_inventory.tsv.gz')
a=read(W/'optimization_v1/rank_scores.tsv.gz')
a=a[a.split.eq('reference')].merge(f[['record_id','element_class','label_status']],on='record_id',validate='one_to_one')
a['source']='DC-TAP held-out'
e=read(W/'optimization_v1/expanded_external_predictions.tsv.gz')
raw=read(W/'audit_final_20261211/gasperini_guide_region_measured_gene.tsv.gz')
labels=raw[['gRNA_group','ENSG','label_status']].drop_duplicates()
assert not labels.duplicated(['gRNA_group','ENSG']).any()
e=e.merge(labels,left_on=['region','gene_id_standard'],right_on=['gRNA_group','ENSG'],validate='one_to_one')
e['source']='Gasperini external';e['cell']='K562';e['element_class']='DHS_candidate'
d=pd.concat([a,e],ignore_index=True)
bed=pd.read_csv(P/'GSE108536_K562_FDR_0.01.bed.gz',sep='\t',header=None,names=['c','s','e','id'])
gas=read(W/'audit_final_20261211/gasperini_regions_original_and_lifted.tsv.gz').rename(columns={'gRNA_group':'region','target_site.chr':'c','target_site.start':'s','target_site.stop':'e'})
dc=read(W/'audit_final_20261211/dc_pairs.tsv.gz')
dc=dc[dc.cell_type.eq('K562')].copy()
dc['region']=dc[['chrom_hg38','start0_hg38','end0_hg38']].astype(str).agg(':'.join,axis=1)
dc=dc.rename(columns={'targeting_chr_hg19':'c','targeting_start_hg19':'s','targeting_end_hg19':'e'})
overlaps=[]
for source,regions in [('Gasperini external',gas),('DC-TAP held-out',dc)]:
    regions=regions[regions.region.isin(d.loc[d.cell.eq('K562')&d.source.eq(source),'region'])]
    for region,c,s0,e0 in regions[['region','c','s','e']].drop_duplicates().itertuples(index=False,name=None):
        hits=bed[(bed.c==c)&(bed.s<e0-1)&(bed.e>s0+1)]
        for i in hits.id:overlaps.append(dict(source=source,region=region,ReSE_id=i))
over=pd.DataFrame(overlaps,columns=['source','region','ReSE_id'])
save(over,'silencer_interval_overlap.tsv')
overlay=d[d.cell.eq('K562')].merge(over[['source','region']].drop_duplicates(),on=['source','region'])
overlay['source']=overlay.source+' + ReSE'
overlay['element_class']='ReSE_overlap'
d=pd.concat([d,overlay],ignore_index=True)
cat=read(W/'optimization_v1/catalog.tsv.gz').set_index('gene_id').gene_symbol
d['symbol']=d.gene_id_standard.map(cat).fillna(d.gene_id_standard)
d['abs_effect']=abs(d.target_effect)
rows=[];lists={}
for (src,cell,region),g in d.groupby(['source','cell','region']):
    assert g.gene_id_standard.is_unique and np.isfinite(g[['selected','nearest','abs_effect']]).all().all()
    n=len(g)
    row=dict(source=src,cell=cell,region=region,category=g.element_class.iloc[0] if g.element_class.nunique()==1 else 'mixed',n=n)
    rows.append(row)
    if n<=20:continue
    # Avoid artificial hits at ties in any of the three lists.
    cols=['selected','abs_effect','nearest']
    ties=[c for c in cols if g[c].nlargest(21).iloc[-2]==g[c].nlargest(21).iloc[-1]]
    row['boundary_ties']=','.join(ties)
    if ties:continue
    t={c:g.nlargest(20,c).gene_id_standard.tolist() for c in cols}
    shared=set(t['selected'])&set(t['abs_effect'])
    x=len(shared);y=len(set(t['nearest'])&set(t['abs_effect']))
    row.update(x=x,y=y,delta=x-y,random=400/n,excess=x-400/n,
               detected=int(g[g.gene_id_standard.isin(shared)].label_status.eq('detectable_effect').sum()),
               unadjusted_random_p=hypergeom.sf(x-1,n,20,20))
    ranks=g[['gene_id_standard','symbol','target_effect','label_status','selected','nearest']].copy()
    for c in cols:ranks[c+'_rank']=g[c].rank(ascending=False,method='min')
    lists[(src,cell,region)]=ranks
r=pd.DataFrame(rows)
save(r,'all_regions.tsv.gz')
valid=r[r.x.notna()].copy()
summary=[];choices=[]
for (src,cell,cl),group in r.groupby(['source','cell','category']):
    for threshold in (21,50):
        eligible=group[group.n.ge(threshold)]
        gg=eligible.dropna(subset=['x'])
        summary.append(dict(source=src,cell=cell,category=cl,min_n=threshold,regions_total=len(group),
            max_n=group.n.max(),size_eligible=len(eligible),evaluated=len(gg),mean_x=gg.x.mean(),
            median_x=gg.x.median(),mean_distance=gg.y.mean(),mean_random=gg.random.mean(),wins=(gg.delta>0).sum(),
            ties=(gg.delta==0).sum(),losses=(gg.delta<0).sum()))
    gg=group.dropna(subset=['x'])
    if len(gg):
        pool=gg[gg.n.ge(50)]
        if not len(pool):pool=gg
        superior=pool[(pool.delta>0)&(pool.excess>0)]
        best=(superior if len(superior) else pool).sort_values(['x','delta','excess','region'],ascending=[False,False,False,True]).iloc[0]
        choices.append(best)
s=pd.DataFrame(summary);save(s,'class_summary.tsv')
evidence=valid[(valid.n>=50)&valid.source.eq('Gasperini external')&valid.detected.gt(0)]
if len(evidence):
    best=evidence.sort_values(['detected','x','delta','region'],ascending=[False,False,False,True]).iloc[0]
    if not any(z.region==best.region and z.source==best.source for z in choices):choices.append(best)
chosen=pd.DataFrame(choices);save(chosen,'examples.tsv')
all_lists=[]
for i,(_,item) in enumerate(chosen.iterrows(),1):
    g=lists[(item.source,item.cell,item.region)].copy()
    g['example']=i;g['region']=item.region;g['source']=item.source;g['cell']=item.cell
    all_lists.append(g)
    l=g.sort_values(['selected_rank','gene_id_standard']).head(20)
    rr=g.sort_values(['abs_effect_rank','gene_id_standard']).head(20)
    fig,ax=plt.subplots(figsize=(8,8))
    ax.set_xlim(0,1);ax.set_ylim(21,0);ax.axis('off')
    ys={k:j for j,k in enumerate(rr.gene_id_standard,1)}
    for j,v in enumerate(l.itertuples(),1):
        match=v.gene_id_standard in ys
        ax.text(.22,j,v.symbol,ha='right',va='center',fontsize=9,color='#006856' if match else '#555555')
        if match:ax.plot([.26,.74],[j,ys[v.gene_id_standard]],color='#298478',alpha=.65)
    for j,v in enumerate(rr.itertuples(),1):ax.text(.78,j,v.symbol,va='center',fontsize=9)
    ax.text(.22,0,'Predicted',ha='right',weight='bold');ax.text(.78,0,'Measured |log2FC|',weight='bold')
    fig.suptitle(f'{item.cell}  {item.category}  |  {item.region}\n{item.source}   N={item.n}   overlap={int(item.x)}/20   nearest={int(item.y)}   random={item.random:.1f}',fontsize=11)
    fig.savefig(P/f'case_{i}.pdf',bbox_inches='tight');plt.close(fig)
save(pd.concat(all_lists),'example_gene_lists.tsv.gz')
fig,ax=plt.subplots(figsize=(7,4))
for (src,cell),g in valid[valid.n.ge(50)&~valid.source.str.endswith(' + ReSE')].groupby(['source','cell']):
    vals=np.sort(g.delta);ax.step(vals,np.arange(1,len(vals)+1)/len(vals),where='post',label=f'{cell} {src} (n={len(vals)})')
ax.axvline(0,color='gray',linestyle='--');ax.set(xlabel='Top-20 overlap gain over nearest genes',ylabel='Cumulative fraction of regions');ax.legend();fig.tight_layout();fig.savefig(P/'all_primary_regions.pdf');plt.close(fig)
print(s.to_string(index=False));print(chosen[['source','cell','region','category','n','x','y','random','detected']].to_string(index=False))
