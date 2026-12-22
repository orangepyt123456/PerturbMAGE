import pathlib,json,hashlib,datetime
import numpy as np,pandas as pd
W=pathlib.Path('/cluster2/huanglab/hluo/PerturbMAGE'); A=W/'audit_final_20261211'; O=W/'regression_inputs_v1_20261212'; O.mkdir(exist_ok=True)
keys=['chrom_hg38','start0_hg38','end0_hg38']; groups=pd.read_csv(A/'all_region_locus_groups.tsv.gz',sep='\t').query("namespace == 'approved_derivative'")[keys+['locus_group']].drop_duplicates()
assert not groups.duplicated(keys).any()
dc=pd.read_csv(A/'dc_pairs.tsv.gz',sep='\t',low_memory=False); be=pd.read_csv(A/'benchmark_pairs.tsv.gz',sep='\t',low_memory=False)
parts=[]; exclusions=[]
for dataset,cells in [(dc,['K562','WTC11']),(be,['HCT116','Jurkat','GM12878'])]:
 for cell in cells:
  isdc=cell in ['K562','WTC11']; c='cell_type' if isdc else 'CellType'; target='log_2_FC_effect_size' if isdc else 'EffectSize'; dist='distance_to_gencode_gene_TSS' if isdc else 'distanceToTSS'; gene='gene_id' if isdc else 'measuredGeneEnsemblId'
  x=dataset[dataset[c].eq(cell)].copy().merge(groups,on=keys,how='left',validate='many_to_one'); x['target_effect']=pd.to_numeric(x[target],errors='coerce'); x['distance_bp']=pd.to_numeric(x[dist],errors='coerce');
  bad=x.locus_group.isna()|~np.isfinite(x.target_effect)|~np.isfinite(x.distance_bp)|x[gene].isna();exclusions.append({'cell':cell,'input':len(x),'missing_group_target_distance_gene':int(bad.sum())});x=x[~bad].copy();
  if isdc:
   controls=x['Positive_Control_DistalElement_Gene'].astype(str).str.lower().eq('true')|x['Positive_Control_selfPromoter'].astype(str).str.lower().eq('true');exclusions[-1]['positive_controls_excluded']=int(controls.sum());x=x[~controls].copy()
  x['cell_background']=cell;x['gene_id_standard']=x[gene];x['effect_scale']='author_log2_fold_change' if isdc else 'harmonized_EffectSize_source_specific_unverified';x['source_file']='dc_pairs.tsv.gz' if isdc else 'benchmark_pairs.tsv.gz';x['record_id']=x['pair_id'];
  du=x.duplicated(['cell_background']+keys+['gene_id_standard'],keep=False);exclusions[-1]['duplicate_key_rows_quarantined']=int(du.sum());x=x[~du].copy()
  x['research_status']='development' if isdc else 'exploratory_native_effect_not_cross_study_comparable'; parts.append(x)
allx=pd.concat(parts,ignore_index=True,sort=False);rng=np.random.default_rng(20261212); unique=np.array(sorted(allx.locus_group.unique()));rng.shuffle(unique);n=len(unique);mapping={g:('train' if i<int(n*.7) else 'validation' if i<int(n*.85) else 'test') for i,g in enumerate(unique)};allx['split']=allx.locus_group.map(mapping)
assert allx.groupby('locus_group').split.nunique().max()==1
for cell,x in allx.groupby('cell_background'):
 cols=['record_id','cell_background','chrom_hg38','start0_hg38','end0_hg38','locus_group','gene_id_standard','target_effect','effect_scale','distance_bp','label_status','source_file','split','research_status'];x[cols].to_csv(O/(cell+'_input.tsv.gz'),sep='\t',index=False,compression='gzip')
 pd.DataFrame([{'cell':cell,'split':s,'rows':len(y),'locus_groups':y.locus_group.nunique(),'effect_min':y.target_effect.min(),'effect_max':y.target_effect.max()} for s,y in x.groupby('split')]).to_csv(O/(cell+'_split_summary.tsv'),sep='\t',index=False)
pd.DataFrame(exclusions).to_csv(O/'exclusions.tsv',sep='\t',index=False)
summary={'seed':20261212,'assignment':'global locus group, 70/15/15 groups','cross_background_group_disjoint':True,'tables':{},'exclusions':exclusions,'warning':'DC-TAP targets author log2FC; other backgrounds EffectSize native not yet harmonized; separate analyses only. Finite effect is not proof of high precision. No training.'}
for cell,x in allx.groupby('cell_background'):summary['tables'][cell]={'rows':len(x),'loci':int(x.locus_group.nunique()),'splits':x.split.value_counts().to_dict(),'effect_scale':x.effect_scale.iloc[0]}
(O/'manifest.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False));print(json.dumps(summary,ensure_ascii=False))
