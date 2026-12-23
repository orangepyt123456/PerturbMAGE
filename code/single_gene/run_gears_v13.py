"""Official GEARS model/loss/training; train-only covariances and input cells."""
import os,sys,json,time,types
from pathlib import Path
R=Path('/cluster3/labData/rchen/ePerturb');sys.path.insert(0,str(R/'scripts'));sys.path.insert(0,str(R/'repos/gene_benchmark/GEARS'))
from native_common_v13 import *
import torch
from gears import PertData,GEARS
from gears.utils import GeneSimNetwork,get_similarity_network,create_cell_graph_dataset_for_prediction
from gears.data_utils import get_DE_genes,get_dropout_non_zero_genes
from torch_geometric.loader import DataLoader

def go_edges(names,gene2go):
 cache=B/'native_go_top21.npz';namefile=B/'native_go_names.json'
 if cache.exists():
  assert json.load(open(namefile))==names;q=np.load(cache);return q['edge'],q['weight']
 terms=sorted(set.union(*(set(gene2go[g]) for g in names)));ti={v:i for i,v in enumerate(terms)};rr=[];cc=[]
 for i,g in enumerate(names):
  v=set(gene2go[g]);rr.extend([i]*len(v));cc.extend(ti[t] for t in v)
 mat=sparse.csr_matrix((np.ones(len(rr),np.float32),(rr,cc)),shape=(len(names),len(terms)));n=np.diff(mat.indptr);edges=[];weights=[]
 for st in range(0,len(names),256):
  co=(mat[st:st+256]@mat.T).tocsr();co.sort_indices()
  for ii in range(co.shape[0]):
   ix=co.indices[co.indptr[ii]:co.indptr[ii+1]];v=co.data[co.indptr[ii]:co.indptr[ii+1]];w=v/(n[st+ii]+n[ix]-v);ok=w>.1;ix=ix[ok];w=w[ok];order=np.argsort(-w,kind='stable')[:21];edges.extend((int(j),st+ii) for j in ix[order]);weights.extend(float(v) for v in w[order])
  print('NATIVE_GO_ROWS',st,len(names),flush=True)
 edge=np.array(edges,np.int64).T;weight=np.array(weights,np.float32);checked=[]
 for target in sorted(set([0,len(names)//2,len(names)-1])):
  terms=set(gene2go[names[target]]);expected=[]
  for source,g in enumerate(names):
   other=set(gene2go[g]);score=len(terms&other)/len(terms|other) if terms|other else 0.
   if score>.1:expected.append((source,score))
  expected=sorted(expected,key=lambda v:(-v[1],v[0]))[:21];take=edge[1]==target;np.testing.assert_array_equal(edge[0,take],[v[0] for v in expected]);np.testing.assert_allclose(weight[take],[v[1] for v in expected],rtol=1e-7,atol=1e-8);checked.append(names[target])
 (B/'go_jaccard_equivalence.json').write_text(json.dumps(dict(status='passed',checked_targets=checked,all_sources_per_target=len(names),native_set_jaccard_and_stable_top21_match=True,test_response_used=False),indent=2));np.savez_compressed(cache,edge=edge,weight=weight);namefile.write_text(json.dumps(names));return edge,weight

def run(fold):
 out=B/fold/'GEARS';out.mkdir(parents=True,exist_ok=True)
 if (out/'completed.json').exists():return
 from native_exact_speed_v13 import verify_and_install
 verify_and_install('GEARS',out/'loss_equivalence.json')
 from gears_setup_exact_v13 import install,dropout
 install(out/'setup_equivalence.json')
 dropout_native=dropout(out/'dropout_equivalence.json')
 torch.manual_seed(20261130);np.random.seed(20261130);torch.set_num_threads(2)
 a,roles=get_data(fold,metadata_only=True);panel=a.var_names.tolist();test=np.flatnonzero(roles=='test');root=B/'gears_resources';root.mkdir(exist_ok=True)
 resource=root/'gene2go_all.pkl'
 if not resource.exists():
  import requests
  response=requests.get('https://dataverse.harvard.edu/api/access/datafile/6153417',timeout=180);response.raise_for_status();tmp=resource.with_suffix('.tmp');tmp.write_bytes(response.content);pickle.load(open(tmp,'rb'));tmp.replace(resource)
 gene2go=pickle.load(open(resource,'rb'));names=sorted(set(U.values())&set(gene2go));vocab=root/'perturbation_vocab.pkl'
 if not vocab.exists():pickle.dump(names,open(vocab,'wb'))
 ge,gw=go_edges(names,gene2go);meta=json.load(open(M/'folds.json'))[fold]
 if meta['kind']=='pathway':
  blocked={U[g] for g in meta['heldout_genes'] if g in U};bad=np.array([n in blocked for n in names]);ok=~bad[ge[0]]&~bad[ge[1]];ge,gw=ge[:,ok],gw[ok]
 groups={};supported=[]
 for i in test:
  r=records[i];key=(r['cell_context'],direction(r));tr=(a.obs.role.to_numpy()=='train')&(a.obs.cell_type.astype(str).to_numpy()==key[0])&(a.obs.direction.to_numpy()==key[1])
  if tr.any() and r['n_targets']<=2 and all(U[g] in names for g in r['ensembl_target'].split(';')):supported.append(int(i));groups.setdefault(key,[]).append(int(i))
 register(out,fold,'GEARS',panel,supported,'Official same-cell-type scope; same perturbation direction; arity<=2; native GO perturbation vocabulary',dict(go_source_sha256=hashlib.sha256(resource.read_bytes()).hexdigest(),go='Native Jaccard>.1 top21 incoming including self; vectorized exact set intersections; heldout pathway endpoints removed',n_go_edges=len(gw)))
 predictions={};training=[]
 if groups and a.isbacked:
  backed=a;a=a.to_memory();backed.file.close()
 for (ctx,sg),indices in groups.items():
  key=hashlib.sha256((ctx+str(sg)).encode()).hexdigest()[:12];dest=out/key;dest.mkdir(exist_ok=True)
  keep=(a.obs.cell_type.astype(str).to_numpy()==ctx)&np.isin(a.obs.direction.to_numpy(),[0,sg]);z=a[keep].copy();z=z[z.obs.condition.astype(str).apply(lambda x:len(x.split('+'))<=2 and all(g=='ctrl' or g in names for g in x.split('+')))].copy()
  role=z.obs.role.astype(str).to_numpy();prepared=dest/'prepared_native.pkl'
  if prepared.exists():z=pickle.load(open(prepared,'rb'));print('NATIVE_STAGE prepared_cache',flush=True)
  else:
   print('NATIVE_STAGE DEGs',len(z),flush=True);z=get_DE_genes(z,False);print('NATIVE_STAGE dropout',flush=True);z=dropout_native(z);pickle.dump(z,open(prepared,'wb'),protocol=4)
  print('NATIVE_STAGE graphs',flush=True)
  data=PertData(str(root),gene_set_path=str(vocab),default_pert_graph=False);data.adata=z;data.dataset_name=fold+'_'+key;data.dataset_path=str(dest);data.data_path=str(out);data.split='no_test';data.seed=20261130;data.train_gene_set_size=1.;data.subgroup=None;data.set_pert_genes();assert data.pert_names.tolist()==names
  data.ctrl_adata=z[(z.obs.condition.astype(str).to_numpy()=='ctrl')&(role=='train')];data.gene_names=z.var.gene_name;data.node_map={n:i for i,n in enumerate(data.gene_names)}
  data.set2conditions={k:z.obs.condition[role==v].astype(str).unique().tolist() for k,v in [('train','train'),('val','inner_val')]}
  from gears_setup_exact_v13 import slim_graph_metadata
  graph_input=slim_graph_metadata(data,z,out/'graph_input_equivalence.json')
  loaders={}
  for split,rr in [('train','train'),('val','inner_val')]:
   zz=graph_input[role==rr];graphs=[]
   for condition in zz.obs.condition.astype(str).unique():graphs.extend(data.create_cell_graph_dataset(zz,condition))
   loaders[split+'_loader']=DataLoader(graphs,batch_size=32,shuffle=(split=='train'),drop_last=(split=='train'))
  data.dataloader=loaders;print('NATIVE_STAGE coexpression',flush=True)
  # Native coexpression algorithm sees training expression only, including when
  # a perturbation identity occurs in both train and inner in different studies.
  (out/data.dataset_name).mkdir(exist_ok=True)
  co=get_similarity_network('co-express',z[role=='train'],.4,20,str(out),data.dataset_name,'no_test',20261130,1.,data.set2conditions)
  cn=GeneSimNetwork(co,data.gene_names.tolist(),data.node_map)
  model=GEARS(data,device='cuda:0');model.model_initialize(G_go=torch.tensor(ge),G_go_weight=torch.tensor(gw),G_coexpress=cn.edge_index,G_coexpress_weight=cn.edge_weight)
  for condition in z.obs.condition.astype(str).unique():
   ix=(role=='train')&(z.obs.condition.astype(str).to_numpy()==condition)
   if ix.any():model.dict_filter[condition]=np.flatnonzero(np.asarray(z.X[ix].sum(0)).ravel()>0)
  print('NATIVE_STAGE training',flush=True)
  if (dest/'saved/model.pt').exists():model.load_pretrained(str(dest/'saved'))
  else:model.train(epochs=20);model.save_model(str(dest/'saved'))
  training.append(dict(context=ctx,direction=sg,n_train=int((role=='train').sum()),n_inner=int((role=='inner_val').sum()),test_fit_cells=0,epochs_budget=20))
  model.best_model.eval()
  for i in indices:
   c=controls(records[i],panel);pert=[U[g] for g in records[i]['ensembl_target'].split(';')];graphs=create_cell_graph_dataset_for_prediction(pert,c,names,'cuda:0',num_samples=128);loader=DataLoader(graphs,batch_size=32,shuffle=False);pp=[]
   with torch.no_grad():
    for batch in loader:pp.append(model.best_model(batch.to('cuda:0')).cpu().numpy())
   predictions[i]=logfc(np.concatenate(pp),c)
  del model,data,z;torch.cuda.empty_cache()
 (out/'training.json').write_text(json.dumps(training,indent=2));save_score(out,fold,'GEARS',panel,supported,np.array([predictions[i] for i in supported],dtype=np.float32).reshape(len(supported),len(panel)));print('GEARS_COMPLETED',fold,len(supported),flush=True)

if __name__=='__main__':run(sys.argv[1])
