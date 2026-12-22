import json,pathlib,time
import numpy as np
R=pathlib.Path('/cluster2/huanglab/hluo/PerturbMAGE/gene_supplement')
S=pathlib.Path('/cluster3/labData/rchen/ePerturb/data/processed/benchmarks')
q=np.load(R/'data/condition_means.npz'); cond=q['conditions'].astype(str).tolist()
def genes(c): return [] if c=='ctrl' else sorted(c.split('_'))
assert all(1<=len(genes(c))<=2 for c in cond if c!='ctrl')
singles=[c for c in cond if len(genes(c))==1]; doubles=[c for c in cond if len(genes(c))==2]
targets=sorted(set(g for c in cond for g in genes(c))); gi={g:i for i,g in enumerate(targets)}
feature=S/'gene_v1_5/features/norman'
ready=json.loads((feature/'ready.json').read_text()); keys=ready['conditions']
def canon(c): return '_'.join(sorted(g for g in c.replace('+','_').split('_') if g!='ctrl'))
ki={canon(c):i for i,c in enumerate(keys)}
channels=ready['active_channels']; order=[ki.get(canon(c),-1) for c in cond]
K=np.zeros((len(channels),len(cond),len(cond)),np.float32)
valid=np.flatnonzero(np.array(order)>=0); srcidx=[order[i] for i in valid]
for j,c in enumerate(channels):
 raw=np.load(feature/(c+'_kernel.npy'),mmap_mode='r')
 K[j][np.ix_(valid,valid)]=raw[np.ix_(srcidx,srcidx)]
old=S/'gene_v1_4/datasets/norman'; oldc=json.loads((old/'Full_X.conditions.json').read_text()); xp=np.load(old/'Full_X.npy'); oi={canon(c):i for i,c in enumerate(oldc)}
xp=xp.copy(); xp[:,:128]=0
print('missing historical conditions', [c for c in cond if canon(c) not in ki],flush=True)
singleX={c:(xp[oi[canon(c)]] if canon(c) in oi else np.zeros(xp.shape[1],np.float32)) for c in singles}
def post(c):
 gs=genes(c); vs=[singleX[g] for g in gs]
 if not vs:return np.zeros(3*xp.shape[1]+1,np.float32)
 if len(vs)==1:return np.r_[vs[0],np.zeros_like(vs[0]),np.zeros_like(vs[0]),1].astype(np.float32)
 return np.r_[vs[0]+vs[1],abs(vs[0]-vs[1]),vs[0]*vs[1],2].astype(np.float32)
X=np.stack([post(c) for c in cond])
np.savez_compressed(R/'data/priors.npz',conditions=np.array(cond),kernels=K,channels=np.array(channels),post=X)
(R/'data/feature_coverage.json').write_text(json.dumps(dict(targets=len(targets),conditions=len(cond),channels=len(channels),kernel_source=str(feature),post_source=str(old),note='Historical label-independent condition kernels; Post from single-target frozen features, graph block zeroed, symmetric sum/abs/product/count. Historical prior exposure possible.'),indent=2))
idx={c:i for i,c in enumerate(cond)}
for seed in [120701,120702,120703]:
 for protocol in ['random','combination']:
  rng=np.random.default_rng(seed)
  if protocol=='random':
   order=rng.permutation(doubles).tolist(); test=order[:26]; val=order[26:47]; train=order[47:]+singles
  else:
   dg=sorted(set(g for c in doubles for g in genes(c))); held=set(rng.choice(dg,round(.35*len(dg)),replace=False))
   eligible=[c for c in doubles if not set(genes(c))&held]; order=rng.permutation(eligible).tolist(); nv=max(1,round(.16*len(order))); nt=max(1,round(.20*len(order)))
   val=order[:nv]; test=order[nv:nv+nt]+[c for c in doubles if set(genes(c))&held]
   train=order[nv+nt:]+[c for c in singles if not set(genes(c))&held]
  seen=set(g for c in train for g in genes(c)); roles={c:'train' for c in train};roles.update({c:'validation' for c in val});roles.update({c:'test' for c in test})
  assert len(roles)==len(train)+len(val)+len(test)
  unseen={c:sum(g not in seen for g in genes(c)) for c in test}
  if protocol=='combination':
   assert all(set(genes(c))<=seen for c in val)
   assert set(g for c in test for g in genes(c) if g in held).isdisjoint(seen)
  obj=dict(seed=seed,protocol=protocol,roles=roles,test_unseen=unseen,train_targets=sorted(seen),counts={str(k):sum(v==k for v in unseen.values()) for k in range(3)},control='training reference only')
  (R/'splits'/f'{protocol}_{seed}.json').write_text(json.dumps(obj,indent=2))
  print(protocol,seed,len(train),len(val),len(test),obj['counts'],flush=True)
