"""Ridge per output with observed-label masks; no target imputation."""
import numpy as np
from sklearn.linear_model import Ridge

class MaskedMultiOutputRidge:
 def __init__(self, alpha=1.0, min_samples=2):
  self.alpha=alpha; self.min_samples=min_samples
 def fit(self,X,Y):
  X=np.asarray(X,dtype=np.float64); Y=np.asarray(Y,dtype=np.float64)
  if not np.isfinite(X).all() or np.isinf(Y).any(): raise ValueError('invalid feature or infinite label')
  valid=np.isfinite(Y)
  self.n_observed_=valid.sum(axis=0)
  self.supported_=self.n_observed_>=self.min_samples
  self.coef_=np.full((Y.shape[1],X.shape[1]),np.nan)
  self.intercept_=np.full(Y.shape[1],np.nan)
  masks,inverse=np.unique(np.packbits(valid,axis=0).T,axis=0,return_inverse=True)
  self.mask_groups_=len(masks)
  for k in range(len(masks)):
   cols=np.flatnonzero((inverse==k)&self.supported_)
   if not len(cols): continue
   rows=valid[:,cols[0]]
   model=Ridge(alpha=self.alpha,solver='cholesky').fit(X[rows],Y[np.ix_(rows,cols)])
   self.coef_[cols]=np.atleast_2d(model.coef_)
   self.intercept_[cols]=np.atleast_1d(model.intercept_)
  return self
 def predict(self,X):
  return np.asarray(X)@self.coef_.T+self.intercept_
