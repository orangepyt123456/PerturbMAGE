from pathlib import Path
import pandas as pd,numpy as np,sys,joblib,gzip,tarfile,json
W=Path(__file__).resolve().parents[2];O=Path(__file__).resolve().parent
sys.path.insert(0,str(W/'optimization_v1'))
from optimize import table,scores,v
registry=pd.read_csv(W/'sil/formal_v1/evidence_registry.tsv',sep='\t')
known={'PBX3_Claudia':('PGK_reporter',.0007),'de_novo_1/unknown_2725':('PGK_reporter',.0001),'QKI_Jonathan':('PGK_reporter',.0029),'ZNF503_Ophelia':('PGK_reporter',.0002),'PAX6_Tarzan':('SC_GFP_reporter',None)}
registry['paper_reporter']=registry.target.map(lambda t:known.get(t,('',None))[0])
registry['reporter_p']=registry.target.map(lambda t:known.get(t,('',None))[1])
registry['endogenous_expression_support']=registry.target.isin(['de_novo_1/unknown_2725','QKI_Jonathan','ZNF503_Ophelia'])
registry.to_csv(O/'corrected_evidence.tsv',sep='\t',index=False)
catalog=pd.read_csv(W/'optimization_v1/catalog.tsv.gz',sep='\t')
catalog=catalog[~catalog.duplicated('gene_symbol',keep=False)]
mapping={'PAX6_Ta':'PAX6_Tarzan','PBX3_Cl':'PBX3_Claudia','QKI_Jo':'QKI_Jonathan','ZNF503_Op':'ZNF503_Ophelia'}
parts=[]
for file in (W/'sil/prepared_v1').glob('*expression.tsv.gz'):
 key=file.name.split('_expression')[0].split('GSE247234_')[-1]
 d=pd.read_csv(file,sep='\t')
 d['target']=mapping[key]
 d=d.merge(registry,on='target').merge(catalog,left_on='gene_symbol',right_on='gene_symbol',suffixes=('','_catalog'))
 d['gene_id_standard']=d.gene_id
 d=d[d.chrom_hg38.eq(d.chrTSS_hg38)].copy()
 d['distance_bp']=abs(d.startTSS_hg38-(d.start0_hg38+d.end0_hg38)/2)
 d=d[d.distance_bp<=1e6]
 d['region']=d.target
 for m in v.M:d[m]=np.nan
 parts.append(d)
d=pd.concat(parts,ignore_index=True)
models,winner=joblib.load(W/'optimization_v1/K562.joblib')
sc=scores(models,d)
sc['selected']=sc[winner]
d.join(sc).to_csv(O/'bulk_case_predictions.tsv.gz',sep='\t',index=False)
result=table(d,sc[['selected','nearest']],['within_region'])
result.to_csv(O/'bulk_case_scores.tsv',sep='\t',index=False)
print(result.groupby(['k','method']).hit.agg(['size','mean']).to_string())
print(d.groupby('target').agg(candidates=('gene_symbol','size'),significant=('padj',lambda x:(x<=.05).sum())).to_string())
archive=tarfile.open(W/'sil/GSE193486_RAW.tar')
for m in archive.getmembers():
 if any(s in m.name for s in ['S1KO','S2KO','DKO','EV_']):
  f=pd.read_csv(gzip.GzipFile(fileobj=archive.extractfile(m)),sep='\t')
  f.to_csv(O/m.name.replace('.gz',''),sep='\t',index=False)
print('New study: 8 transcript quantification tables prepared. ENST to gene reference and exact S1/S2 coordinates remain required.')
