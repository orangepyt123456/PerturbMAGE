"""Recover only supported Scouter queries from existing trained networks.

Original GenePT lacks some gene targets. Never zero-fill, retrain, expand the
learned vocabulary, or change successfully frozen jobs.
"""
from native_common_1207 import *
from run_scouter_1207 import embeddings
from scouter import Scouter,ScouterData
import torch,random

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def run(name,split_seed,seed):
 out=B/'results'/name/str(split_seed)/str(seed)/'Scouter'
 if (out/'completed.json').exists():
  existing=json.load(open(out/'completed.json'))
  if existing.get('extra',{}).get('partial_target_coverage') is not True:
   print('REFUSED_SUCCESSFUL_JOB',name,split_seed,seed,flush=True);return
 if (out/'repair_completed.json').exists():print('REPAIR_ALREADY_COMPLETE',flush=True);return
 checkpoint=out/'network.pt';assert checkpoint.is_file(),'Inference repair requires existing trained network'
 before=sha(checkpoint);torch.set_num_threads(2)
 np.random.seed(seed);random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
 a,roles,t,degs,genes=load(name,split_seed,seed,True)
 original_conditions=a.obs.condition.astype(str);original_role=a.obs.role.astype(str)
 e=embeddings();covered=set(e.index)
 supported=lambda c:all(g in covered for g in c.split('+'))
 missing={part:sorted(c for c in roles[part] if not supported(c)) for part in ['train','val','test']}
 dropped_train=a.obs_names[(original_role=='train')&~original_conditions.map(supported)].tolist()
 dropped_val=a.obs_names[(original_role=='val')&~original_conditions.map(supported)].tolist()
 assert set(original_conditions)&set(roles['test'])==set()
 d=ScouterData(a,e,'condition','gene_name');d.setup_ad('embd_index',slim=False)
 assert d.adata.var.gene_name.astype(str).tolist()==genes.tolist()
 assert d.embd.index.tolist()==e.index.tolist(),'Embedding order changed during setup'
 role=d.adata.obs.role.astype(str);d.train_adata=d.adata[role=='train'].copy();d.val_adata=d.adata[role=='val'].copy();d.test_adata=d.adata[:0].copy()
 if not (d.val_adata.obs.condition.astype(str)=='ctrl').any():
  d.val_adata=ad.concat([d.val_adata,d.train_adata[d.train_adata.obs.condition.astype(str)=='ctrl'].copy()],join='inner',merge='same',uns_merge='same')
 assert set(d.val_adata.obs_names[d.val_adata.obs.condition.astype(str)!='ctrl']).isdisjoint(d.train_adata.obs_names)
 d.train_adata.uns['gene_idx_non_zeros']={c:np.flatnonzero(y!=0) for c,y in t.items()}
 model=Scouter(d,device='cuda:0');model.model_init()
 assert set(model.ctrl_adata.obs.role.astype(str))=={'train'}
 state=torch.load(checkpoint,map_location='cuda:0')
 # Verify all published frozen embeddings and every trained tensor unchanged.
 torch.testing.assert_close(state['embd'],model.network.state_dict()['embd'],rtol=0,atol=0)
 model.network.load_state_dict(state)
 for key,value in model.network.state_dict().items():torch.testing.assert_close(value,state[key],rtol=0,atol=0)
 def predict(part,path):
  cs=sorted(c for c in roles[part] if c!='ctrl' and supported(c));values=[]
  for c in cs:values.append(model.pred([c],n_pred=300,seed=seed)[c].mean(0))
  array=np.stack(values) if values else np.empty((0,len(genes)))
  assert np.isfinite(array).all()
  np.savez_compressed(path,conditions=np.array(cs,dtype=str),mean_logrna=array,gene_names=np.array(genes,dtype=str))
  return cs
 val=predict('val',out/'validation_predictions.npz');test=predict('test',out/'predictions_pretest.npz')
 coverage=dict(status='partial_target_coverage' if missing['val'] or missing['test'] else 'full_query_target_coverage',missing_conditions=missing,n_declared={k:len([c for c in roles[k] if c!='ctrl']) for k in roles},n_supported_validation=len(val),n_supported_test=len(test),n_training_cells_dropped_due_to_missing_embedding=len(dropped_train),n_validation_cells_dropped_due_to_missing_embedding=len(dropped_val),dropped_training_condition_counts=original_conditions.loc[dropped_train].value_counts().to_dict(),n_actual_training_cells=d.train_adata.n_obs,n_actual_validation_perturbed_cells=int((d.val_adata.obs.condition.astype(str)!='ctrl').sum()),reason='Original frozen GenePT vocabulary absent targets, metadata-only eligibility; no target RNA used to exclude',test_response_read=False)
 (out/'coverage.json').write_text(json.dumps(coverage,indent=2))
 protocol=dict(status='passed',checkpoint_before_sha256=before,checkpoint_after_sha256=sha(checkpoint),training_performed=False,inference_only=True,learned_tensors_bitwise_equal=True,frozen_embedding_tensor_bitwise_equal=True,missing_embedding_policy='Partial predictions only; no zero/random/mean fallback',prediction_controls=300,control_role='train only',training_seed=seed,original_fit_dropped_unsupported_training_cells=True)
 assert before==sha(checkpoint)
 (out/'repair_protocol.json').write_text(json.dumps(protocol,indent=2))
 extra=dict(checkpoint=str(checkpoint),checkpoint_sha256=before,partial_target_coverage=bool(missing['test']),partial_validation_coverage=bool(missing['val']),coverage_file=str(out/'coverage.json'),repair_protocol=str(out/'repair_protocol.json'),training_performed=False,test_RNA_in_fit=False)
 (out/'completed.json').write_text(json.dumps(dict(status='predictions_ready_for_separate_scoring',name=name,split_seed=split_seed,training_seed=seed,test_RNA_in_fit=False,development_reuse=True,new_blind_test=False,extra=extra),indent=2))
 files=[checkpoint,out/'predictions_pretest.npz',out/'validation_predictions.npz',out/'coverage.json',out/'repair_protocol.json',Path(__file__),Path(__file__).with_name('run_scouter_1207.py'),Path(__file__).with_name('native_common_1207.py')]
 (out/'repair_source_freeze.json').write_text(json.dumps({str(p):sha(p) for p in files},indent=2));(out/'repair_completed.json').write_text(json.dumps(dict(status='passed',n_test_predictions=len(test),n_missing_test=len(missing['test']),checkpoint_unchanged=True),indent=2));print('SCOUTER_INFERENCE_REPAIRED',name,split_seed,seed,len(test),flush=True)

if __name__=='__main__':locked_run(run,'Scouter')
