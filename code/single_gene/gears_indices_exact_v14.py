"""Cache only constant index tensors, never embeddings, graphs or learned values."""
import inspect,textwrap,json,copy,time
import numpy as np,torch
def install(model,batch,out):
 import gears.model as mod
 cls=type(model);native=cls.forward;source=textwrap.dedent(inspect.getsource(native))
 old="num_graphs = len(data.batch.unique())";assert old in source;source=source.replace(old,'num_graphs = data.num_graphs')
 old="torch.LongTensor(list(range(self.num_genes))).repeat(num_graphs, ).to(self.args['device'])";assert source.count(old)==2;source=source.replace(old,"_constant_indices(self, 'gene', num_graphs)")
 old="torch.LongTensor(list(range(self.num_perts))).to(self.args['device'])";assert old in source;source=source.replace(old,"_constant_indices(self, 'pert', 1)")
 def indices(self,kind,repeats):
  if not hasattr(self,'_index_cache_v14'):self._index_cache_v14={}
  key=(kind,int(repeats),str(self.args['device']))
  if key not in self._index_cache_v14:
   n=self.num_genes if kind=='gene' else self.num_perts;self._index_cache_v14[key]=torch.arange(n,device=self.args['device'],dtype=torch.long).repeat(repeats)
  return self._index_cache_v14[key]
 scope=dict(mod.__dict__);scope['_constant_indices']=indices;exec(compile(source,'<cached-native-GEARS-indices>','exec'),scope);fast=scope['forward'];assert batch.num_graphs==len(batch.batch.unique());left=copy.deepcopy(model);right=copy.deepcopy(model);checks=[];rng=torch.get_rng_state();cuda_rng=torch.cuda.get_rng_state_all()
 for training in [True,False]:
  left.train(training);right.train(training);left.zero_grad();right.zero_grad();torch.set_rng_state(rng);torch.cuda.set_rng_state_all(cuda_rng);a=native(left,batch);state_after=torch.get_rng_state();cuda_after=torch.cuda.get_rng_state_all();torch.set_rng_state(rng);torch.cuda.set_rng_state_all(cuda_rng);b=fast(right,batch);torch.testing.assert_close(a,b,rtol=2e-5,atol=2e-6);assert torch.equal(state_after,torch.get_rng_state());assert all(torch.equal(x,y) for x,y in zip(cuda_after,torch.cuda.get_rng_state_all()));maxgrad=0
  if training:
   a.square().mean().backward();b.square().mean().backward()
   for (k,p),(kk,q) in zip(left.named_parameters(),right.named_parameters()):
    assert k==kk
    if p.grad is None:assert q.grad is None;continue
    torch.testing.assert_close(p.grad,q.grad,rtol=5e-4,atol=3e-6);maxgrad=max(maxgrad,float((p.grad-q.grad).abs().max()))
   for k,v in left.named_buffers():torch.testing.assert_close(v,dict(right.named_buffers())[k],rtol=2e-6,atol=2e-7)
  checks.append(dict(training=training,max_output_error=float((a-b).abs().max()),max_gradient_error=maxgrad))
 torch.set_rng_state(rng);torch.cuda.set_rng_state_all(cuda_rng);del left,right;cls.forward=fast;out.write_text(json.dumps(dict(status='passed',changes='Use native PyG num_graphs metadata and cache identical constant long index tensors. Every embedding, GNN, normalization, decoder, loss and optimizer operation remains native.',checks=checks,RNG_preserved=True,model_inputs=int(batch.num_graphs)),indent=2));print('GEARS_CONSTANT_INDICES_VERIFIED',flush=True)
