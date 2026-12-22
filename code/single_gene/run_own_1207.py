"""No test RNA or test DEG loader: main Full, Agent-only, Post-only fits."""
import sys,json,pickle,hashlib
from pathlib import Path
import numpy as np
from full_stack_1207 import fit_and_predict
R=Path('/cluster3/labData/rchen/ePerturb');B=R/'data/processed/benchmarks/gene_1207'
def run(name,split_seed,training_seed):
 assert name in ['k562','rpe1','hepg2'] and split_seed in [120701,120702,120703] and training_seed in [1,2,3]
 p=B/'datasets'/name;out=B/'results'/name/str(split_seed)/str(training_seed);out.mkdir(parents=True,exist_ok=True)
 if (out/'main_completed.json').exists():return
 roles=json.load(open(p/f'split_{split_seed}.json'));tr=np.array(roles['train_idx']);va=np.array(roles['val_idx']);te=np.array(roles['test_idx']);cs=json.load(open(p/'conditions.json'));gm=json.load(open(p/'gene_metadata.json'));X=np.load(p/'Xpost.npy');Y=np.load(p/f'Y_training_{split_seed}.npy');assert np.isnan(Y[va]).all() and np.isnan(Y[te]).all();panels={int(k):v for k,v in json.load(open(p/f'panels_training_{split_seed}.json')).items()};src=json.load(open(p/'feature_source.json'));rr=np.load(p/'kernel_rows.npy');Ks=[np.load(Path(src['path'])/(c+'_kernel.npy'),mmap_mode='r')[np.ix_(rr,rr)] for c in src['active_channels']]
 config=dict(name=name,split_seed=split_seed,training_seed=training_seed,fit_seed=split_seed*10+training_seed,full_experts=['Agent-only','Post-only'],post_alphas=[.01,.1,1.,10.,100.,1000.],fusion_reg=1e-4,channel_reg=1e-4,channel_repeats=2,channel_cv=3,post_alpha_cv=3,full_nested_cv=3,neighbor_count=16,similarity_power=2,development_reuse=True,test_Y='NaN',validation_labels_used_for_fit=False)
 (out/'own_configuration.json').write_text(json.dumps(config,indent=2))
 result=fit_and_predict(X,Y,tr,va,te,Ks,panels,seed=split_seed*10+training_seed);control=np.load(p/'control_mean.npy');checkpoint=out/'full_stack_parameters.pkl';result['parameters']['channel_names']=['Train-mean']+src['active_channels'];pickle.dump(result['parameters'],open(checkpoint,'wb'));np.save(out/'strict_training_OOF.npy',result['training_OOF']);(out/'access_audit.json').write_text(json.dumps(dict(nested_folds=result['nested_folds'],access_audit=result['access_audit'],validation_labels_used_for_fit=False,test_labels_used=False),indent=2))
 for label in ['Full','Agent-only','Post-only']:
  dest=out/label;dest.mkdir(exist_ok=True)
  for part,rows,filename in [('blind',te,'predictions_pretest.npz'),('validation',va,'validation_predictions.npz')]:np.savez_compressed(dest/filename,conditions=np.array([cs[i] for i in rows]),mean_logrna=result[part][label]+control,gene_names=np.array(gm['gene_names']))
  (dest/'completed.json').write_text(json.dumps(dict(status='predictions_ready_for_separate_scoring',checkpoint=str(checkpoint),checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),development_reuse=True,new_blind_test=False,test_RNA_in_fit=False,definition='Calibrated Agent plus Post-only nonnegative two-expert stack' if label=='Full' else label),indent=2))
 freeze={str(f.relative_to(out)):hashlib.sha256(f.read_bytes()).hexdigest() for f in [checkpoint,out/'strict_training_OOF.npy',out/'access_audit.json',out/'own_configuration.json']+[f for label in ['Full','Agent-only','Post-only'] for f in (out/label).glob('*.npz')]}
 freeze['source_full_stack_sha256']=hashlib.sha256(Path(__file__).with_name('full_stack_1207.py').read_bytes()).hexdigest();freeze['source_own_runner_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest();(out/'prediction_freeze.json').write_text(json.dumps(dict(status='predictions_frozen_before_separate_scoring',sha256=freeze),indent=2))
 (out/'main_completed.json').write_text(json.dumps(dict(status='passed',full_weights=result['parameters']['full_weights'].tolist(),post_selected_alpha=result['parameters']['components']['post']['alpha']),indent=2));print('OWN_1207_DONE',name,split_seed,training_seed,flush=True)
if __name__=='__main__':run(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]))
