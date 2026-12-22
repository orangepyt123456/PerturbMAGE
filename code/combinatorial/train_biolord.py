import json,pathlib,sys,time,random
import numpy as np,pandas as pd,torch,anndata as ad,scvi
from scipy import sparse
S=pathlib.Path('/cluster3/labData/rchen/ePerturb')
sys.path.insert(0,str(S/'repos/gene_benchmark/biolord/src'))
import biolord
R=pathlib.Path('/cluster2/huanglab/hluo/PerturbMAGE/gene_supplement')
G=S/'data/processed/benchmarks/gene_1207/gears_resources/k562'
protocol=sys.argv[1];split=int(sys.argv[2]);seed=int(sys.argv[3]);t=time.monotonic()
out=R/'models'/f'biolord_{protocol}_{split}_{seed}';out.mkdir(exist_ok=True)
if (out/'completed.json').exists():sys.exit(0)
torch.set_num_threads(2);np.random.seed(seed);torch.manual_seed(seed);scvi.settings.seed=seed
q=np.load(R/'data/condition_means.npz');cond=q['conditions'].astype(str);genes=q['gene_names'].astype(str);Y=q['mean_logrna'];ci={c:i for i,c in enumerate(cond)}
roles=json.loads((R/'splits'/f'{protocol}_{split}.json').read_text())['roles']
tr=[c for c,r in roles.items() if r=='train']+['ctrl'];va=[c for c,r in roles.items() if r=='validation'];te=[c for c,r in roles.items() if r=='test']
names=json.loads((G/'native_go_names.json').read_text());ni={g:i for i,g in enumerate(names)}
z=np.load(G/'native_go_top21.npz');gm=sparse.csr_matrix((z['weight'],(z['edge'][1],z['edge'][0])),shape=(len(names),len(names)))
def attr(c):
 gs=[] if c=='ctrl' else c.split('_')
 return sum((gm.getrow(ni[g]) for g in gs if g in ni),sparse.csr_matrix((1,len(names)),dtype=np.float32))
allc=tr+va+te;A=sparse.vstack([attr(c) for c in allc]);keep=np.asarray(abs(A).sum(0)).ravel()>0;A=A[:,keep].toarray().astype(np.float32);attrs=dict(zip(allc,A))
fit=tr+va;assert not set(fit)&set(te)
a=ad.AnnData(Y[[ci[c] for c in fit]].astype(np.float32),obs=pd.DataFrame({'condition':fit,'split':['train']*len(tr)+['test']*len(va)},index=fit),var=pd.DataFrame(index=genes))
a.obsm['perturbation_neighbors']=np.stack([attrs[c] for c in fit])
params=dict(attribute_nn_width=64,attribute_nn_depth=6,use_batch_norm=False,use_layer_norm=False,attribute_dropout_rate=.1,seed=seed,n_latent_attribute_ordered=512,n_latent_attribute_categorical=16,reconstruction_penalty=1000.,unknown_attribute_penalty=10000.,decoder_width=64,decoder_depth=1,decoder_activation=False,attribute_nn_activation=False,unknown_attributes=False)
plan=dict(attribute_nn_lr=.001,attribute_nn_wd=4e-8,step_size_lr=45,cosine_scheduler=True,scheduler_final_lr=1e-5,decoder_lr=.001,decoder_wd=.01,n_epochs_warmup=0)
biolord.Biolord.setup_anndata(a,ordered_attributes_keys=['perturbation_neighbors'],categorical_attributes_keys=None,retrieval_attribute_key=None)
m=biolord.Biolord(a,n_latent=32,model_name='PerturbMAGE_'+str(seed),module_params=params,train_classifiers=False,split_key='split')
m.train(max_epochs=400,batch_size=32,plan_kwargs=plan,early_stopping=True,early_stopping_patience=10,check_val_every_n_epoch=5,num_workers=1,enable_checkpointing=False,enable_progress_bar=False,logger=False,accelerator='gpu',device=[0])
m.save(str(out/'checkpoint'),overwrite=True)
control=a[a.obs.condition=='ctrl'].copy();assert control.n_obs==1
pred=[];covered=[]
for c in te:
 if c!='ctrl' and any(g not in ni for g in c.split('_')):continue
 query=control.copy();query.obsm['perturbation_neighbors']=attrs[c][None,:]
 response=m.predict(query,batch_size=1)[0]
 pred.append(np.asarray(response.X).reshape(-1)-Y[ci['ctrl']]);covered.append(c)
np.savez_compressed(R/'predictions'/f'biolord_{protocol}_{split}_{seed}.npz',conditions=np.array(covered),genes=genes,delta=np.stack(pred))
(out/'completed.json').write_text(json.dumps(dict(seconds=time.monotonic()-t,params=params,training=plan,epochs_max=400,unsupported=[c for c in te if c not in covered],representation='Sum of frozen GO-neighbor vectors; native pseudobulk Biolord',test_labels_used=False),indent=2))
print('BIOLORD_DONE',round(time.monotonic()-t,1),flush=True)
