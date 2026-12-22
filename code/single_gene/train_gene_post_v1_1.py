"""Observed-label Ridge post-training. No holdout evaluation."""
import os,json,gzip,csv,pickle
from datetime import datetime,timezone
import numpy as np,pyarrow.parquet as pq
from masked_ridge_v1 import MaskedMultiOutputRidge
R='/cluster3/labData/rchen/ePerturb'
L=R+'/data/processed/labels/gene_v1'; O=R+'/data/processed/models/gene_post_v1_1'
def main():
 audit=json.load(open(L+'/qc_label_values_v1.json'))
 if not audit['all_missing_explained_by_absent_genes']: raise ValueError('label audit failed; inspect unexpected missing values')
 f=np.load(R+'/data/processed/features/gene_v1_1/perturbation_channel_features_v1.npz',allow_pickle=True)
 all_ids=np.asarray(f['perturbation_id']).astype(str); split=np.asarray(f['split']).astype(str)
 take=(split=='train')&(np.asarray(f['inner_val_flag'])==0)
 ids=all_ids[take]; X=np.asarray(f['X'][take],dtype=np.float64)
 if len(set(ids))!=len(ids): raise ValueError('duplicate feature IDs')
 wanted=set(ids)
 manifest={r['perturbation_id']:r for r in csv.DictReader(gzip.open(L+'/manifest.tsv.gz','rt'),delimiter='\t')}
 if any(manifest[i]['split']!='train' or int(manifest[i]['inner_val_flag'])!=0 for i in ids): raise ValueError('split mismatch')
 datasets=sorted({manifest[i]['dataset'] for i in ids})
 t=pq.read_table(L+'/pseudobulk_log2fc.parquet',filters=[('dataset','in',datasets)],columns=['perturbation_id','log2fc'])
 positions={p:i for i,p in enumerate(t['perturbation_id'].to_pylist())}
 if len(positions)!=len(t): raise ValueError('duplicate label IDs')
 Y=np.vstack([np.asarray(t['log2fc'][positions[i]].as_py(),dtype=np.float32) for i in ids])
 del t
 genes=[r['ensembl_id'] for r in csv.DictReader(gzip.open(L+'/ensembl_id_order.tsv.gz','rt'),delimiter='\t')]
 assert Y.shape==(len(ids),len(genes))
 print('FITTING',X.shape,Y.shape,flush=True)
 model=MaskedMultiOutputRidge(alpha=1.0).fit(X,Y)
 pred=model.predict(X).astype(np.float32)
 obs=np.isfinite(Y); valid=obs&np.isfinite(pred)
 if not np.isfinite(pred[:,model.supported_]).all(): raise ValueError('nonfinite supported predictions')
 correlations=[]
 for a,b,m in zip(Y,pred,valid):
  if m.sum()>=2 and np.std(a[m])>1e-8 and np.std(b[m])>1e-8: correlations.append(float(np.corrcoef(a[m],b[m])[0,1]))
 os.makedirs(O,exist_ok=True)
 with open(O+'/ridge_multioutput_v1.pkl','wb') as h: pickle.dump({'model':model,'alpha':1.0,'train_mask_rule':'train & ~inner_val','gene_ids':genes,'feature_count':X.shape[1]},h)
 np.savez_compressed(O+'/train_fit_log2fc_v1.npz',perturbation_id=ids,ensembl_ids=np.array(genes),log2fc_obs=Y,observed_mask=obs,log2fc_pred=pred,supported_gene_mask=model.supported_)
 np.savez_compressed(O+'/ridge_coefficients_v1.npz',coef=model.coef_,intercept=model.intercept_,n_observed=model.n_observed_,ensembl_ids=np.array(genes),supported=model.supported_)
 qc=dict(built_at=datetime.now(timezone.utc).isoformat(),n_train_profiles=len(ids),n_features=X.shape[1],n_genes=Y.shape[1],n_supported_genes=int(model.supported_.sum()),n_unsupported_genes=int((~model.supported_).sum()),n_mask_groups=model.mask_groups_,observed_targets=int(obs.sum()),missing_targets=int((~obs).sum()),model='observed-label grouped Ridge',alpha=1.0,min_observations_per_gene=2,median_pearson_train_fit=float(np.median(correlations)),all_supported_predictions_finite=True,n_holdout_profiles_used=0,n_inner_val_profiles_used=0,note='Training fit only; no holdout EVAL or ablation. Missing target genes are not imputed; unsupported outputs remain NaN.',model_path=O+'/ridge_multioutput_v1.pkl',predictions_path=O+'/train_fit_log2fc_v1.npz')
 json.dump(qc,open(O+'/qc_post_train_v1.json','w'),indent=2)
 print(json.dumps(qc,indent=2),flush=True)
if __name__=='__main__': main()
