"""Train-only models and Agent inner-validation selection. Never scores test rows."""
import os,sys,json,pickle,hashlib
from pathlib import Path
import numpy as np
from sklearn.linear_model import Ridge
R=Path('/cluster3/labData/rchen/ePerturb');sys.path.insert(0,str(R/'scripts'))
from gene_system_v12 import GENES,GI,propagate,activation
from scipy import sparse
class ObservedRidgeV12:
 def __init__(self,alpha=1.):self.alpha=alpha
 def fit(self,X,Y):
  X=np.asarray(X,np.float64);Y=np.asarray(Y,np.float64)
  if not np.isfinite(X).all() or np.isinf(Y).any():raise ValueError('nonfinite training values')
  self.mean_=X.mean(0);self.scale_=X.std(0);self.scale_[self.scale_<1e-8]=1;Z=(X-self.mean_)/self.scale_
  valid=np.isfinite(Y);self.n_observed_=valid.sum(0);self.supported_=self.n_observed_>=2;self.coef_=np.full((Y.shape[1],X.shape[1]),np.nan);self.intercept_=np.full(Y.shape[1],np.nan)
  groups={}
  # Same observation-mask bytes, packed along contiguous rows for large matrices.
  for j,key in enumerate(np.packbits(np.ascontiguousarray(valid.T),axis=1)):
   if self.supported_[j]:groups.setdefault(key.tobytes(),[]).append(j)
  self.n_mask_groups_=len(groups)
  # Exact sufficient statistics avoid rescanning all training rows for each
  # missing-gene pattern. No change to alpha, centering, objective or fit rows.
  from scipy.linalg import cho_factor,cho_solve
  _,representatives,row_group=np.unique(np.packbits(valid,axis=1),axis=0,return_index=True,return_inverse=True)
  grams=[];sums=[];counts=[]
  for g in range(len(representatives)):
   zz=Z[row_group==g];grams.append(zz.T@zz);sums.append(zz.sum(0));counts.append(len(zz))
  grams=np.asarray(grams);sums=np.asarray(sums);counts=np.asarray(counts);xy=Z.T@np.where(valid,Y,0.);sy=np.nansum(Y,axis=0)
  for count,cols in enumerate(groups.values()):
   active=valid[representatives,cols[0]];n=counts[active].sum();sx=sums[active].sum(0);gram=grams[active].sum(0)-np.outer(sx,sx)/n;gram.flat[::len(gram)+1]+=self.alpha
   rhs=xy[:,cols]-sx[:,None]*(sy[cols]/n);coef=cho_solve(cho_factor(gram,lower=True,check_finite=False),rhs,check_finite=False)
   self.coef_[cols]=coef.T;self.intercept_[cols]=sy[cols]/n-(sx/n)@coef
   if count%64==0:print('RIDGE_MASK_GROUP',count,len(groups),flush=True)
  return self
 def predict(self,X):return ((np.asarray(X)-self.mean_)/self.scale_)@self.coef_.T+self.intercept_
def check_model(m,X,Y):
 pred=m.predict(X[:16]);assert np.isfinite(pred[:,m.supported_]).all();tested=[]
 for j in np.flatnonzero(m.supported_)[::max(1,int(m.supported_.sum())//3)][:3]:
  ok=np.isfinite(Y[:,j]);z=(X[ok]-m.mean_)/m.scale_;ref=Ridge(alpha=m.alpha,solver='cholesky').fit(z,Y[ok,j]);np.testing.assert_allclose(ref.coef_,m.coef_[j],rtol=1e-5,atol=1e-7);tested.append(int(j))
 return dict(finite_supported_predictions=True,independent_gene_refits=tested)
def train_fold(fold_name,variant):
 from train_system_v12 import ObservedRidgeV12 as StableClass
 F=R/'data/processed/features/gene_v1_2';L=R/'data/processed/labels/gene_v1_2';M=R/'data/metadata/gene_v1_2';O=R/'data/processed/models/gene_post_v1_2'/fold_name/variant;O.mkdir(parents=True,exist_ok=True)
 roles=np.load(M/(fold_name+'_roles.npy'));idx=np.flatnonzero(roles=='train');assert len(idx)>10
 folds=json.load(open(M/'folds.json'));feature_path=F/(fold_name+'_X.npy') if folds[fold_name]['kind']=='pathway' else F/'X.npy'
 X=np.load(feature_path,mmap_mode='r')[idx].astype(np.float64);Y=np.load(L/'log2fc.npy',mmap_mode='r')[idx]
 groups=json.load(open(F/'feature_groups.json'))
 if variant=='post_only':X[:,groups['graph']]=0
 print('TRAIN_START',fold_name,variant,X.shape,Y.shape,flush=True);model=StableClass(alpha=1).fit(X,Y);checks=check_model(model,X,Y)
 with open(O/'model.pkl','wb') as h:pickle.dump(model,h)
 reloaded=pickle.load(open(O/'model.pkl','rb'));np.testing.assert_allclose(reloaded.predict(X[:8]),model.predict(X[:8]),equal_nan=True)
 np.savez_compressed(O/'model_parameters.npz',coef=model.coef_,intercept=model.intercept_,feature_mean=model.mean_,feature_scale=model.scale_,supported=model.supported_,n_observed=model.n_observed_,ensembl_ids=np.array(GENES))
 np.save(O/'training_profile_indices.npy',idx)
 if fold_name=='development' and variant=='full':
  out=np.lib.format.open_memmap(O/'train_fit_log2fc.npy',mode='w+',dtype='float32',shape=Y.shape)
  for start in range(0,len(X),256):out[start:start+256]=model.predict(X[start:start+256]).astype(np.float32)
  out.flush()
 qc=dict(status='passed',fold=fold_name,variant=variant,n_train_profiles=len(idx),n_genes=Y.shape[1],n_features=X.shape[1],n_supported_genes=int(model.supported_.sum()),n_mask_groups=model.n_mask_groups_,test_rows_fit=0,inner_rows_fit=0,model_reload_matches=True,loss='observed-label MSE + alpha1 L2; train-only feature standardization',checks=checks,test_metrics_computed=False,train_indices_sha256=hashlib.sha256(idx.tobytes()).hexdigest())
 (O/'qc_model.json').write_text(json.dumps(qc,indent=2));print('TRAIN_DONE',fold_name,variant,flush=True)
def tune_agent():
 M=R/'data/metadata/gene_v1_2';L=R/'data/processed/labels/gene_v1_2';records=json.load(open(L/'manifest.json'));folds=json.load(open(M/'folds.json'));Y=np.load(L/'log2fc.npy',mmap_mode='r');G=R/'data/processed/graphs/gene_v1_2';generic=sparse.load_npz(G/'generic_signed.npz');k562=sparse.load_npz(G/'K562_signed.npz');cache={};result={}
 # Cached sufficient statistics contain only each profile's own prediction/label,
 # and are included in a fold's selection only when its role is inner_val.
 for fold,meta in folds.items():
  roles=np.load(meta['roles_path']);inner=np.flatnonzero(roles=='inner_val');candidates=[]
  for depth in [1,2,3]:
   xy=xx=yy=0.;n=0
   for i in inner:
    key=(int(i),depth)
    if key not in cache:
     r=records[i];a=propagate(k562 if r['cell_context']=='K562' else generic,r['ensembl_target'].split(';'),activation(r['dataset']),depth);y=Y[i];ok=np.isfinite(y);cache[key]=(float(a[ok]@y[ok]),float(a[ok]@a[ok]),float(y[ok]@y[ok]),int(ok.sum()))
    ay,aa,y2,nn=cache[key];xy+=ay;xx+=aa;yy+=y2;n+=nn
   scale=float(np.clip(xy/xx,0,2)) if xx else 0.;loss=(yy-2*scale*xy+scale*scale*xx)/max(n,1);candidates.append(dict(depth=depth,scale=scale,inner_mse=loss))
  best=min(candidates,key=lambda q:q['inner_mse']);result[fold]=dict(**best,inner_profiles=len(inner),test_profiles_used=0,channel_weights_fitted=False,decay=.5,selection='fold-specific inner_val MSE only')
  print('AGENT_READY',fold,len(inner),flush=True)
 O=R/'data/processed/models/gene_agent_v1_2';O.mkdir(parents=True,exist_ok=True);(O/'fold_parameters.json').write_text(json.dumps(result,indent=2));(O/'qc_agent.json').write_text(json.dumps(dict(status='passed',n_folds=len(result),test_metrics_computed=False,n_channel_weights_fitted=0),indent=2))
if __name__=='__main__':
 if sys.argv[1]=='agent':tune_agent()
 else:train_fold(sys.argv[1],sys.argv[2])
