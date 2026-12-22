import pathlib,json,hashlib,datetime
import pandas as pd,numpy as np
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from scipy.stats import pearsonr,spearmanr
W=pathlib.Path('/cluster2/huanglab/hluo/PerturbMAGE');I=W/'regression_inputs_v1_20261212';O=W/'baselines_v1_20261212';O.mkdir(exist_ok=True)
results=[];preds=[]; models={}
for f in sorted(I.glob('*_input.tsv.gz')):
 d=pd.read_csv(f,sep='\t');cell=d.cell_background.iloc[0];tr=d[d.split=='train'];va=d[d.split=='validation'];te=d[d.split=='test'];assert not set(tr.locus_group)&set(te.locus_group);assert not set(va.locus_group)&set(te.locus_group)
 trainx=np.log1p(np.abs(tr.distance_bp.to_numpy())).reshape(-1,1);testx=np.log1p(np.abs(te.distance_bp.to_numpy())).reshape(-1,1); y=te.target_effect.to_numpy();fit=make_pipeline(StandardScaler(),Ridge(alpha=1.0));fit.fit(trainx,tr.target_effect)
 for name,yp in [('zero',np.zeros(len(te))),('train_mean',np.full(len(te),tr.target_effect.mean())),('distance_ridge',fit.predict(testx))]:
  error=yp-y;mse=float(np.mean(error**2));den=float(np.mean(y**2));mask=np.abs(y)>=.1
  results.append(dict(cell=cell,scale=te.effect_scale.iloc[0],model=name,n=len(y),loci=te.locus_group.nunique(),mse=mse,mae=float(np.mean(np.abs(error))),nmse_vs_zero=mse/den if den else None,pearson=float(pearsonr(yp,y).statistic) if np.std(yp)>1e-12 and np.std(y)>1e-12 else None,spearman=float(spearmanr(yp,y).statistic) if np.std(yp)>1e-12 and np.std(y)>1e-12 else None,direction_agreement_abs_effect_ge_0_1=float(np.mean(np.sign(yp[mask])==np.sign(y[mask]))) if mask.any() else None,direction_n=int(mask.sum())))
  z=te[['record_id','cell_background','locus_group','target_effect','distance_bp','effect_scale']].copy();z['model']=name;z['prediction']=yp;preds.append(z)
 models[cell]={'train_mean':float(tr.target_effect.mean()),'ridge_alpha':1.0,'training_x_mean':float(fit[0].mean_[0]),'training_x_scale':float(fit[0].scale_[0]),'ridge_coefficient':float(fit[1].coef_[0]),'ridge_intercept':float(fit[1].intercept_),'n_train':len(tr),'n_validation':len(va),'n_test':len(te)}
pd.DataFrame(results).to_csv(O/'metrics.tsv',sep='\t',index=False);pd.concat(preds).to_csv(O/'test_predictions.tsv.gz',sep='\t',index=False,compression='gzip');(O/'models.json').write_text(json.dumps(models,indent=2));(O/'config.json').write_text(json.dumps({'split':'regression_inputs_v1_20261212','feature':'log1p(abs(distance_bp))','ridge_alpha':1.0,'scaler':'fit training only','seed':'split 20261212','direction_threshold':0.1,'other_backgrounds':'exploratory native EffectSize unverified','test_use':'development evaluation'},indent=2));print(pd.DataFrame(results).to_string(index=False))
