"""Native Scouter on development cells only; sealed-target predictions, no scoring."""
import sys,random
from native_common_1207 import *
from scouter import Scouter,ScouterData
import torch

def embeddings():
 e=pd.DataFrame(pickle.load(open(R/'data/raw/priors/GenePT_gene_embedding_ada_text.pickle','rb'))).T
 for old,new in {'SARS':'SARS1','DARS':'DARS1','QARS':'QARS1','TARS':'TARS1','HARS':'HARS1','CARS':'CARS1','SRPR':'SRPRA','MARS':'MARS1','AARS':'AARS1','SLMO2':'PRELID3B'}.items():
  if old not in e.index and new in e.index:e.loc[old]=e.loc[new]
 e.loc['ctrl']=0
 return e

def run(name,split_seed,seed):
 out=B/'results'/name/str(split_seed)/str(seed)/'Scouter';out.mkdir(parents=True,exist_ok=True)
 if (out/'completed.json').exists() and (out/'validation_predictions.npz').exists():return
 from native_exact_speed_v13 import verify_and_install
 verify_and_install('Scouter',out/'loss_equivalence.json')
 np.random.seed(seed);random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed);torch.set_num_threads(2)
 a,roles,t,degs,genes=load(name,split_seed,seed,expression=True)
 assert set(a.obs.role.astype(str))<= {'train','val'}
 assert not set(a.obs.condition.astype(str))&set(roles['test'])
 z=train_cells(a,roles);del a
 d=ScouterData(z,embeddings(),'condition','gene_name');d.setup_ad('embd_index',slim=False);assert d.adata.var.gene_name.astype(str).tolist()==genes.tolist(),'Scouter output gene order changed'
 role=d.adata.obs.role.astype(str)
 d.train_adata=d.adata[role=='train'].copy();d.val_adata=d.adata[role=='val'].copy();d.test_adata=d.adata[:0].copy()
 assert d.train_adata.n_obs and d.val_adata.n_obs
 assert (d.train_adata.obs.condition.astype(str)=='ctrl').any()
 assert set(d.train_adata.obs_names).isdisjoint(d.val_adata.obs_names)
 # Native BalancedDataset requires controls in each split. These are shared
 # training references, never validation/test control responses or scored rows.
 if not (d.val_adata.obs.condition.astype(str)=='ctrl').any():
  reference=d.train_adata[d.train_adata.obs.condition.astype(str)=='ctrl'].copy()
  d.val_adata=ad.concat([d.val_adata,reference],join='inner',merge='same',uns_merge='same')
 assert set(d.val_adata.obs_names[d.val_adata.obs.condition.astype(str)!='ctrl']).isdisjoint(d.train_adata.obs_names)
 nz={c:np.flatnonzero(y!=0).tolist() for c,y in t.items()};nz['ctrl']=np.flatnonzero(t['ctrl']).tolist()
 d.train_adata.uns['gene_idx_non_zeros']={c:np.asarray(ix,int) for c,ix in nz.items() if c in set(roles['train'])|set(roles['val'])}
 model=Scouter(d,device='cuda:0')
 assert set(model.ctrl_adata.obs_names)<=set(d.train_adata.obs_names)
 assert set(model.ctrl_adata.obs.role.astype(str))=={'train'}
 assert sparse.issparse(model.ctrl_adata.X),'Native Scouter pred expects sparse control X'
 model.model_init();checkpoint=out/'network.pt'
 if checkpoint.exists():model.network.load_state_dict(torch.load(checkpoint,map_location='cuda:0'))
 else:
  model.train(n_epochs=40,loss_lambda=.5,lr=.001,patience=5)
  torch.save(model.network.state_dict(),checkpoint)
  (out/'loss_history.json').write_text(json.dumps(model.loss_history))
 covered=set(d.embd.index);pred={};unsupported=[]
 valconditions=sorted(c for c in roles['val'] if c!='ctrl');valpred=[]
 for c in valconditions:
  assert all(g in covered for g in c.split('+')),c
  valpred.append(model.pred([c],n_pred=300,seed=seed)[c].mean(0))
 np.savez_compressed(out/'validation_predictions.npz',conditions=np.array(valconditions),mean_logrna=np.stack(valpred),gene_names=np.asarray(genes))
 for c in roles['test']:
  if all(g in covered for g in c.split('+')):pred[c]=model.pred([c],n_pred=300,seed=seed)[c].mean(0)
  else:unsupported.append(c)
 finish(name,split_seed,seed,'Scouter',pred,dict(training_cells=d.train_adata.n_obs,validation_cells=d.val_adata.n_obs,validation_perturbed_cells=int((d.val_adata.obs.condition.astype(str)!='ctrl').sum()),validation_control_reference='Shared training controls; never scored as validation perturbations',test_fit_cells=0,full_frozen_embedding_vocabulary=True,unsupported_embedding=unsupported,epochs_budget=40,seed=seed,lambda_=.5,lr=.001,patience=5,checkpoint=str(checkpoint),prediction_controls=300,control_role='train only',parameter_source='Pre-specified shared native .5 parameter recipe for K562/RPE1/HepG2',test_response_access=False))


if __name__=='__main__':locked_run(run,'Scouter')
