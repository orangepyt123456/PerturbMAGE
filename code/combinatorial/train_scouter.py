import json,pathlib,sys,time,pickle,random
import numpy as np,pandas as pd,torch,anndata as ad
from scipy import sparse
from scouter import Scouter,ScouterData
R=pathlib.Path('/cluster2/huanglab/hluo/PerturbMAGE/gene_supplement')
S=pathlib.Path('/cluster3/labData/rchen/ePerturb')
protocol=sys.argv[1]; split=int(sys.argv[2]); seed=int(sys.argv[3]); t=time.monotonic()
out=R/'models'/f'Scouter_{protocol}_{split}_{seed}';out.mkdir(exist_ok=True)
if (out/'completed.json').exists():sys.exit(0)
torch.set_num_threads(2);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed);np.random.seed(seed);random.seed(seed)
q=np.load(R/'data/condition_means.npz');cond=q['conditions'].astype(str);genes=q['gene_names'].astype(str);ci={c:i for i,c in enumerate(cond)}
roles=json.loads((R/'splits'/f'{protocol}_{split}.json').read_text())['roles']
tr=[c for c,r in roles.items() if r=='train'];va=[c for c,r in roles.items() if r=='validation'];te=[c for c,r in roles.items() if r=='test']
def fmt(c):return 'ctrl' if c=='ctrl' else '+'.join((c.split('_')+['ctrl'])[:2])
emb=pd.DataFrame(pickle.load(open(S/'data/raw/priors/GenePT_gene_embedding_ada_text.pickle','rb'))).T
for old,new in {'SARS':'SARS1','DARS':'DARS1','QARS':'QARS1','TARS':'TARS1','HARS':'HARS1','CARS':'CARS1','SRPR':'SRPRA','MARS':'MARS1','AARS':'AARS1','SLMO2':'PRELID3B'}.items():
 if old not in emb.index and new in emb.index:emb.loc[old]=emb.loc[new]
emb.loc['ctrl']=0
missing=[c for c in tr+va+te if any(g not in emb.index for g in c.split('_'))]
tr=[c for c in tr if c not in missing];va=[c for c in va if c not in missing];te=[c for c in te if c not in missing]
assert tr and va and te
targets=sorted(set(g for c in tr+va+te for g in fmt(c).split('+'))|{'ctrl'});emb=emb.loc[targets]
codes=np.load(R/'data/cell_condition_codes.npy');x=sparse.load_npz(R/'data/native_cells.npz').tocsr()
rng=np.random.default_rng(seed+split);ctrlids=np.flatnonzero(codes==ci['ctrl']);ctrlids=rng.choice(ctrlids,min(1024,len(ctrlids)),replace=False)
rows=np.r_[np.flatnonzero(np.isin(codes,[ci[c] for c in tr+va])),ctrlids]
labels=[fmt(cond[i]) for i in codes[rows]]; assert not set(labels)&set(map(fmt,te))
z=ad.AnnData(x[rows],obs=pd.DataFrame({'condition':labels},index=[str(i) for i in rows]),var=pd.DataFrame({'gene_name':genes},index=genes))
d=ScouterData(z,emb,'condition','gene_name');d.setup_ad('embd_index',slim=False)
labs=d.adata.obs.condition.astype(str);trainset=set(map(fmt,tr))|{'ctrl'};valset=set(map(fmt,va))|{'ctrl'}
d.train_adata=d.adata[labs.isin(trainset)].copy();d.val_adata=d.adata[labs.isin(valset)].copy();d.test_adata=d.adata[:0].copy()
# Nonzero indices are computed exclusively from development cells.
nz={}
for c in sorted(trainset|valset):
 rr=np.flatnonzero(np.array(labels)==c)
 nz[c]=np.flatnonzero(np.asarray(z.X[rr].sum(0)).ravel()>0)
d.train_adata.uns['gene_idx_non_zeros']=nz
model=Scouter(d,device='cuda:0');model.model_init()
model.train(n_epochs=40,loss_lambda=.5,lr=.001,patience=5,batch_size=256)
torch.save(dict(state_dict=model.network.state_dict(),embedding=emb.to_numpy(),embedding_names=targets,genes=genes.tolist(),history=model.loss_history),out/'checkpoint.pt')
pred=[]
for c in te:
 p=model.pred([fmt(c)],n_pred=64,seed=seed)[fmt(c)].mean(0)
 pred.append(p-q['mean_logrna'][ci['ctrl']])
np.savez_compressed(R/'predictions'/f'Scouter_{protocol}_{split}_{seed}.npz',conditions=np.array(te),genes=genes,delta=np.stack(pred))
(out/'completed.json').write_text(json.dumps(dict(seconds=time.monotonic()-t,history=model.loss_history,unsupported=missing,epochs_budget=40,seed=seed,control_cells=1024,prediction_controls=64,test_labels_used=False),indent=2))
print('SCOUTER_DONE',round(time.monotonic()-t,1),flush=True)
