import json,pathlib,sys,time,os,pickle,random
import numpy as np,torch
from scipy import sparse
from types import SimpleNamespace
from gears.model import GEARS_Model
from gears.utils import loss_fct
R=pathlib.Path('/cluster2/huanglab/hluo/PerturbMAGE/gene_supplement')
S=pathlib.Path('/cluster3/labData/rchen/ePerturb/data/processed/benchmarks/gene_1207/gears_resources/k562')
protocol=sys.argv[1]; split=int(sys.argv[2]); seed=int(sys.argv[3]); start=time.monotonic()
out=R/'models'/f'GEARS_{protocol}_{split}_{seed}';out.mkdir(exist_ok=True)
if (out/'completed.json').exists(): sys.exit(0)
torch.set_num_threads(2);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed);rng=np.random.default_rng(seed+split)
q=np.load(R/'data/condition_means.npz'); cond=q['conditions'].astype(str); genes=q['gene_names'].astype(str); means=q['mean_logrna'].astype(float); ci={c:i for i,c in enumerate(cond)}; gi={g:i for i,g in enumerate(genes)}
roles=json.loads((R/'splits'/f'{protocol}_{split}.json').read_text())['roles']
tr=[ci[c] for c,r in roles.items() if r=='train']; va=[ci[c] for c,r in roles.items() if r=='validation']; te=[ci[c] for c,r in roles.items() if r=='test']
codes=np.load(R/'data/cell_condition_codes.npy'); cells=sparse.load_npz(R/'data/native_cells.npz').tocsr()
ctrlidx=np.flatnonzero(codes==ci['ctrl']); traincells=np.flatnonzero(np.isin(codes,tr)); valcells=np.flatnonzero(np.isin(codes,va))
assert not set(codes[traincells])&set(te)
names=json.loads((S/'native_go_names.json').read_text()); ni={g:i for i,g in enumerate(names)}
qgo=np.load(S/'native_go_top21.npz');go=qgo['edge']; gw=qgo['weight']
targets=lambda c: str(c).split('_') if c!='ctrl' else []
unsupported=[str(c) for c in cond if any(g not in ni for g in targets(c))]
bad=set(unsupported); tr=[i for i in tr if cond[i] not in bad]; va=[i for i in va if cond[i] not in bad]; te=[i for i in te if cond[i] not in bad]; traincells=np.flatnonzero(np.isin(codes,tr)); valcells=np.flatnonzero(np.isin(codes,va)); print('GO_UNSUPPORTED',unsupported,flush=True)
# Coexpression graph estimated from training cells and training controls only.
graphfile=R/'data'/f'coexpression_{protocol}_{split}.npz'
if graphfile.exists():
 z=np.load(graphfile); co=z['edge']; cw=z['weight']
else:
 sample=rng.choice(np.r_[traincells,ctrlidx],size=min(4096,len(traincells)+len(ctrlidx)),replace=False)
 a=cells[sample].toarray().astype(np.float32);a-=a.mean(0);sd=np.sqrt((a*a).sum(0));a/=np.maximum(sd,1e-8)
 edges=[];ws=[]
 for j in range(0,len(genes),128):
  corr=a[:,j:j+128].T@a
  for k,row in enumerate(corr):
   row[j+k]=0; ix=np.argsort(-row,kind='stable')[:20];ix=ix[row[ix]>.4]
   edges.extend((int(i),j+k) for i in ix);ws.extend(row[ix].tolist())
 co=np.array(edges,dtype=np.int64).T;cw=np.array(ws,np.float32)
 np.savez_compressed(graphfile,edge=co,weight=cw)
print('GRAPH_READY',co.shape,'GO',go.shape,'seconds',round(time.monotonic()-start,1),flush=True)
device='cuda:0'
config=dict(num_genes=len(genes),num_perts=len(names),hidden_size=64,uncertainty=False,num_go_gnn_layers=1,num_gene_gnn_layers=1,decoder_hidden_size=16,no_perturb=False,device=device,G_go=torch.as_tensor(go,dtype=torch.long),G_go_weight=torch.as_tensor(gw),G_coexpress=torch.as_tensor(co,dtype=torch.long),G_coexpress_weight=torch.as_tensor(cw))
model=GEARS_Model(config).to(device);opt=torch.optim.Adam(model.parameters(),lr=.001,weight_decay=.0005); sched=torch.optim.lr_scheduler.StepLR(opt,step_size=1,gamma=.5)
ctrl=means[ci['ctrl']].astype(np.float32); ctrl_t=torch.as_tensor(ctrl,device=device)
idxs={i:[ni[g] for g in targets(cond[i])] for i in tr+va+te}
filters={str(cond[i]):np.flatnonzero(means[i]!=0) for i in tr+va}
filters={k:torch.as_tensor(v,dtype=torch.long,device=device) for k,v in filters.items()}
def batch(rows,controls):
 x=torch.as_tensor(cells[controls].toarray(),device=device)
 y=torch.as_tensor(cells[rows].toarray(),device=device)
 cc=codes[rows]; n=len(rows)
 # GEARS_Model consumes graph IDs, perturbation indices, and basal expression.
 b=SimpleNamespace(x=x.reshape(-1,1),batch=torch.arange(n,device=device).repeat_interleave(len(genes)),pert_idx=[idxs[int(i)] for i in cc])
 return b,y,[str(cond[i]) for i in cc]
def batches(rows,shuffle):
 rows=rng.permutation(rows) if shuffle else rows
 for j in range(0,len(rows)-31,32):
  rr=rows[j:j+32]; cc=rng.choice(ctrlidx,len(rr));yield batch(rr,cc)
best=float('inf');beststate=None;history=[]
for epoch in range(15):
 model.train();ls=[]
 for b,y,c in batches(traincells,True):
  opt.zero_grad();p=model(b);loss=loss_fct(p,y,c,ctrl=ctrl_t,direction_lambda=.1,dict_filter=filters)
  loss.backward();torch.nn.utils.clip_grad_value_(model.parameters(),1);opt.step();ls.append(float(loss.detach()))
 sched.step();model.eval();vl=[]
 with torch.no_grad():
  for b,y,c in batches(valcells,False):
   p=model(b);vl.append(float(loss_fct(p,y,c,ctrl=ctrl_t,direction_lambda=.1,dict_filter=filters)))
 v=float(np.mean(vl));history.append(dict(epoch=epoch+1,train_loss=float(np.mean(ls)),validation_loss=v))
 print('EPOCH',epoch+1,'train',history[-1]['train_loss'],'val',v,'elapsed',round(time.monotonic()-start,1),flush=True)
 if v<best:
  best=v;beststate={k:t.detach().cpu().clone() for k,t in model.state_dict().items()}
  torch.save(dict(state_dict=beststate,config={k:v for k,v in config.items()},names=names,genes=genes.tolist()),out/'checkpoint.pt')
model.load_state_dict(beststate);model.eval()
pred=[]
with torch.no_grad():
 for i in te:
  b=SimpleNamespace(x=ctrl_t.reshape(-1,1),batch=torch.zeros(len(genes),dtype=torch.long,device=device),pert_idx=[idxs[i]])
  pred.append(model(b).cpu().numpy()[0]-ctrl)
np.savez_compressed(R/'predictions'/f'GEARS_{protocol}_{split}_{seed}.npz',conditions=cond[te],genes=genes,delta=np.stack(pred))
(out/'completed.json').write_text(json.dumps(dict(seconds=time.monotonic()-start,history=history,graph='Training-cell sample 4096 coexpression; frozen GO graph',epochs=15,batch_size=32,validation='native loss',prediction='mean control; GEARS basal input enters output additively',test_labels_used=False),indent=2))
print('GEARS_DONE',round(time.monotonic()-start,1),flush=True)
