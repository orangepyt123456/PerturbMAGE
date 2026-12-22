from pathlib import Path
import gzip,re
import pandas as pd,numpy as np
O=Path(__file__).resolve().parent
W=O.parents[1]
r={}
with gzip.open(O/'gencode.v29.annotation.gtf.gz','rt') as f:
 for line in f:
  if line.startswith('#'):continue
  cols=line.split('\t')
  if cols[2]!='transcript':continue
  a=dict(re.findall(r'(\w+) "([^"]+)"',cols[8]))
  r[a['transcript_id'].split('.')[0]]=a['gene_id'].split('.')[0]
samples={}
for f in O.glob('GSM*RNAseq*.tsv'):
 d=pd.read_csv(f,sep='\t',usecols=['target_id','tpm','est_counts'])
 d['gene_id']=d.target_id.str.split('.').str[0].map(r)
 print(f.name,'mapped TPM fraction',d.loc[d.gene_id.notna(),'tpm'].sum()/d.tpm.sum())
 samples[f.stem.split('_RNAseq_')[1]]=d.groupby('gene_id')[['tpm','est_counts']].sum()
assert set(samples)=={f'{g}_rep{i}' for g in ['EV','S1KO','S2KO','DKO'] for i in [1,2]}
cat=pd.read_csv(W/'optimization_v1/catalog.tsv.gz',sep='\t')
cat=cat[cat.chrTSS_hg38.eq('chr5')].copy()
anchor=cat.loc[cat.gene_symbol.eq('FGF18'),'startTSS_hg38'].iloc[0]
cat=cat[abs(cat.startTSS_hg38-anchor)<=1e6]
rows=[]
for g in ['S1KO','S2KO','DKO']:
 q=pd.concat([samples[k].tpm.rename(k) for k in ['EV_rep1','EV_rep2',g+'_rep1',g+'_rep2']],axis=1).dropna()
 q.columns=['ev1','ev2','ko1','ko2']
 q=q[q.max(axis=1)>=1].reset_index().merge(cat,on='gene_id',validate='one_to_one')
 q['condition']=g
 q['log2_tpm_ratio']=np.log2((q[['ko1','ko2']].mean(axis=1)+.1)/(q[['ev1','ev2']].mean(axis=1)+.1))
 q['all_replicates_same_direction']=(q[['ko1','ko2']].min(axis=1)>q[['ev1','ev2']].max(axis=1))|(q[['ko1','ko2']].max(axis=1)<q[['ev1','ev2']].min(axis=1))
 q['observed_rank']=q.log2_tpm_ratio.abs().rank(ascending=False,method='min')
 rows.append(q)
d=pd.concat(rows).sort_values(['condition','observed_rank'])
d.to_csv(O/'fgf18_locus_observed_ranks.tsv',sep='\t',index=False)
print(d.groupby('condition').size())
print(d[d.gene_symbol.eq('FGF18')][['condition','log2_tpm_ratio','observed_rank','all_replicates_same_direction']].to_string(index=False))
