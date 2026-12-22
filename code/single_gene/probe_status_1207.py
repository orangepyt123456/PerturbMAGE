import json,collections
from pathlib import Path
import numpy as np
R=Path('/cluster3/labData/rchen/ePerturb');O=R/'reports/gene_1207';B=R/'data/processed/benchmarks/gene_1207'
out={}
for mode in ['own','native','ablation','frozen']:
 p=O/(mode+'_queue.json')
 if p.exists():
  q=json.load(open(p));out[mode]={'counts':dict(collections.Counter(x['status'] for x in q.values())),'running':[k for k,v in q.items() if v['status']=='running'],'failed':[k for k,v in q.items() if v['status']=='failed']}
for name in ['k562','rpe1','hepg2']:
 q=np.load(B/'datasets'/name/'truth_all.npz',allow_pickle=True);g=q['gene_names'].astype(str).tolist();ids=q['gene_ids'].astype(str).tolist();out[name]={'duplicate_gene_symbols':{k:v for k,v in collections.Counter(g).items() if v>1},'duplicate_gene_ids':{k:v for k,v in collections.Counter(ids).items() if v>1},'native_development_ready':[s for s in [120701,120702,120703] if (B/'datasets'/name/'development'/str(s)/'completed.json').exists()]}
for f in ['prepare_cells.log','score.log','run_gears_1207.py_hepg2_120701_1.log','run_scouter_1207.py_hepg2_120701_1.log','perturbnet_source.log','new_rpe1_metadata.log']:
 p=O/'logs'/f
 if p.exists():out[f]=p.read_text(errors='replace').splitlines()[-8:]
(O/'progress_snapshot.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
