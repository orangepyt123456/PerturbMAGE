from optimize import *
from types import FunctionType
import inspect
# Reuse the original external eligibility and de-duplication logic verbatim.
src=inspect.getsource(v.external)
src=src[:src.index('    if len(d):')]+'    return d\n'
scope=dict(vars(v))
scope['read']=lambda path: v.read(O/'catalog.tsv.gz') if path==D/'gene_catalog.tsv' else v.read(path)
exec(src,scope)
d=scope['external']().rename(columns={'gRNA_group':'region'})
mods,winner=joblib.load(O/'K562.joblib')
s=scores(mods,d);s['selected']=s[winner]
orig=set(v.read(D/'gene_catalog.tsv').gene_id)
d['old_catalog']=d.gene_id_standard.isin(orig)
d['has_training_history']=d.gene_id_standard.isin(mods['history'][1])
results=table(d,s,['within_region','within_gene'])
results.to_csv(O/'expanded_external_scores.tsv.gz',sep='\t',index=False)
d[['region','gene_id_standard','target_effect','old_catalog','has_training_history']].join(s).to_csv(O/'expanded_external_predictions.tsv.gz',sep='\t',index=False)
print('Measured pairs',len(d),'regions',d.region.nunique(),'added pairs',(~d.old_catalog).sum(),'genes',d.gene_id_standard.nunique())
for k,g in results[results.axis.eq('within_region')].groupby('k'):
    a=g.pivot(index='panel',columns='method',values='hit')
    delta=(a.selected-a.nearest).to_numpy()
    ci=np.quantile(np.random.default_rng(42).choice(delta,(2500,len(delta))).mean(axis=1),[.025,.975])
    print(k,len(a),a.selected.mean(),a.nearest.mean(),ci)
