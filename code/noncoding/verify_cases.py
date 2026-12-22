from pathlib import Path
import sys
import pandas as pd
import numpy as np
P=Path(__file__).resolve().parent
sys.path.insert(0,str(P.parent/'optimization_v1'))
import catalog_opt as cli
def read(n):return pd.read_csv(n,sep='\t',low_memory=False)
examples=read(P/'examples.tsv')
lists=read(P/'example_gene_lists.tsv.gz')
raw=read(P.parent/'audit_final_20261211/gasperini_regions_original_and_lifted.tsv.gz').set_index('gRNA_group')
out=[]
for i,r in examples.iterrows():
    if r.source.startswith('DC'):
        c,s,e=r.region.split(':')
    else:
        a=raw.loc[r.region];c,s,e=a.chrom_hg38,a.start0_hg38,a.end0_hg38
    panel=lists[lists.example.eq(i+1)]
    d=cli.run(r.cell,c,int(s),int(e))
    pred=d.nlargest(20,'rank_score')
    true=set(panel.loc[panel.abs_effect_rank<=20,'gene_id_standard'])
    assert len(true)==20
    measured=set(panel.gene_id_standard)
    tied=len(d)>20 and d.rank_score.nlargest(21).iloc[-1]==d.rank_score.nlargest(21).iloc[-2]
    out.append(dict(example=i+1,region=r.region,chrom=c,start=s,end=e,all_candidates=len(d),
                    available_measured=len(set(d.gene_id_standard)&measured),
                    boundary_tie=tied,model_top20_measured=len(set(pred.gene_id_standard)&measured) if not tied else np.nan,
                    observed_top20_hits=len(set(pred.gene_id_standard)&true) if not tied else np.nan))
pd.DataFrame(out).to_csv(P/'unrestricted_examples.tsv',sep='\t',index=False)
print(pd.DataFrame(out).to_string(index=False))
