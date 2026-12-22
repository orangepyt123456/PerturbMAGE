from pathlib import Path
import pandas as pd,numpy as np
O=Path(__file__).resolve().parent; W=O.parents[1]
r=pd.read_csv(O/'ranking.tsv.gz',sep='\t')
m=pd.read_csv(O/'metrics.tsv',sep='\t')
print(m.groupby(['cell','model']).mse.mean().to_string())
s=r[r.axis.eq('within_region')].groupby(['cell','split','k','method']).hit.agg(['size','mean']).reset_index()
s.to_csv(O/'topk_summary.tsv',sep='\t',index=False)
print(s[s.split.eq('reference')&s.method.isin(['Full','nearest','four'])].to_string(index=False))
p=pd.read_csv(O/'predictions.tsv.gz',sep='\t')
out=[]
for key,g in p.groupby(['cell','split','region']):
 if len(g)<=20:continue
 truth=g.target_effect.abs().rank(ascending=False,method='max').le(20)
 if truth.sum()!=20:continue
 for method in ['Full','four','nearest']:
  v=g[method] if method=='nearest' else g[method].abs()
  lo=v.rank(ascending=False,method='min')-1
  hi=v.rank(ascending=False,method='max')
  hits=((20-lo)/(hi-lo)).clip(0,1)*truth
  out.append([*key,method,len(g),hits.sum(),hits[g.label_status.eq('detectable_effect')].sum(),400/len(g)])
pd.DataFrame(out,columns=['cell','split','region','method','n','hits','detectable_hits','random_expected']).to_csv(O/'top20_cases.tsv',sep='\t',index=False)
print(pd.DataFrame(out).query("1 == 'reference'") if False else 'Top20 available '+str(len(out)//3))
cat=pd.read_csv(W/'optimization_v1/catalog.tsv.gz',sep='\t')
for f in (W/'ins/prepared_v1').glob('*replicates.tsv.gz'):
 a=pd.read_csv(f,sep='\t')
 anchor=f.name.split('-')[0]
 ref=cat[cat.gene_symbol.eq(anchor)]
 assert len(ref)==1
 ref=ref.iloc[0]
 x=a.merge(cat[['gene_id','chrTSS_hg38','startTSS_hg38']],left_on='gene_id_standard',right_on='gene_id',validate='many_to_one')
 x=x[x.chrTSS_hg38.eq(ref.chrTSS_hg38)&x.startTSS_hg38.sub(ref.startTSS_hg38).abs().le(1e6)].copy()
 ctrl=[c for c in x if 'contrl' in c];ko=[c for c in x if 'RNA-seq' in c and c not in ctrl]
 assert len(ctrl)==len(ko)==2
 x=x[x[ctrl+ko].max(axis=1)>=1]
 x['log2_expression_ratio']=np.log2((x[ko].mean(axis=1)+.1)/(x[ctrl].mean(axis=1)+.1))
 x['all_replicates_same_direction']=(x[ko].min(axis=1)>x[ctrl].max(axis=1))|(x[ko].max(axis=1)<x[ctrl].min(axis=1))
 x['observed_rank']=x.log2_expression_ratio.abs().rank(ascending=False,method='min')
 x.sort_values('observed_rank').to_csv(O/f'{anchor}_external_observed.tsv',sep='\t',index=False)
 print(anchor,len(x),x[x.gene_symbol.eq(anchor)][['observed_rank','log2_expression_ratio']].to_numpy())
