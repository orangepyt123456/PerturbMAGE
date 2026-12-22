from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
R=Path('result')
O=R/'comparison_1216'
def read(p): return pd.read_csv(p,sep='\t')
def save(d,n): d.to_csv(O/(n+'_1216.tsv'),sep='\t',index=False)
def figure(f,n):
    for ext in ('pdf','png'): f.savefig(O/(n+'_1216.'+ext),dpi=300,bbox_inches='tight')
    plt.close(f)
plt.rcParams.update({'pdf.fonttype':42,'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
models=['Agent','Post','Full','Nearest gene']
e=read('enh/topk_v1_20261212/region_scores.tsv.gz')
v=read('enh/topk_v2_20261212/feature_inventory.tsv.gz')
coords=['cell_background','chrom_hg38','start0_hg38','end0_hg38']
# Restrict to enhancer-annotated regions, using the inventory classification.
print(v.element_class.value_counts().to_dict())
key=v.loc[v.element_class.eq('H3K27ac_candidate'),coords].drop_duplicates()
if key.empty:
    key=v.loc[v.element_class.str.contains('enhancer',case=False,na=False),coords].drop_duplicates()
print('enhancer key',len(key))
e=e[e.k.eq(1)&e.split.eq('reference')].merge(key,on=coords)
e=e.assign(panel=e[coords[1:]].astype(str).agg(':'.join,axis=1)).rename(columns={'cell_background':'cell','model':'method','fraction':'hit'})
e['method']=e.method.replace('distance','Nearest gene')
panels=[]
for name,d in [('Enhancer candidate',e),('Promoter',read('pro/three_routes_v1/ranking_panel_scores.tsv.gz')),('CTCF candidate',read('ins/model_v1/ranking.tsv.gz'))]:
    if 'axis' in d:
        d=d[d.axis.eq('within_region')&d.k.eq(1)&d.split.eq('reference')].copy()
        d['method']=d.method.replace('nearest','Nearest gene')
    wide=d[d.method.isin(models)].pivot(index=['cell','panel'],columns='method',values='hit').dropna(subset=models)
    assert set(wide.index.get_level_values('cell'))=={'K562','WTC11'},name
    panels.append(wide.reset_index().assign(element=name))
paired=pd.concat(panels,ignore_index=True)
save(paired,'main_top1_by_site')
q=paired.melt(id_vars=['element','cell','panel'],value_vars=models,var_name='method',value_name='hit').groupby(['element','cell','method'],sort=False).hit.agg(sites='size',rate='mean').reset_index()
save(q,'main_top1')
f,axs=plt.subplots(1,3,figsize=(12,3.7),sharey=True)
colors=['#719BB9','#AD8CB6','#207668','#A7AEB6']
for ax,(el,g) in zip(axs,q.groupby('element',sort=False)):
    for j,(m,c) in enumerate(zip(models,colors)):
        w=g[g.method.eq(m)].set_index('cell').loc[['K562','WTC11']]
        ax.bar(np.arange(2)+(j-1.5)*.20,w.rate,.18,color=c,label=m)
    ax.set_title(el)
    ax.set_xticks([0,1],[f'{cell}\n(n={g[g.cell.eq(cell)].sites.iloc[0]})' for cell in ['K562','WTC11']])
    ax.set_ylim(0,1)
    ax.grid(axis='y',alpha=.18)
    ax.set_axisbelow(True)
axs[0].set_ylabel('Top-1 hit rate')
f.legend(*axs[0].get_legend_handles_labels(),loc='upper center',ncol=4,frameon=False)
f.subplots_adjust(top=.81,bottom=.2,wspace=.16)
figure(f,'main_top1')
b=read('enh/delivery_5_8/internal_scores.tsv.gz')
b=b[b.k.eq(1)&b.category.eq('H3K27ac_candidate')&b.model.isin(['before','after'])]
w=b.pivot(index=['cell','split','region'],columns='model',values='overlap').dropna()
w['delta']=w.after-w.before
save(w.reset_index(),'enhancer_signal_by_site')
m=w.groupby(['cell','split']).agg(sites=('before','size'),before=('before','mean'),after=('after','mean'),delta=('delta','mean')).reset_index()
save(m,'enhancer_signal')
f,axs=plt.subplots(1,2,figsize=(9,4),sharey=True)
for ax,(cell,g) in zip(axs,m.groupby('cell')):
    g=g.set_index('split')
    order=['reference']+sorted(set(g.index)-{'reference'})
    g=g.loc[order]
    x=np.arange(len(g))
    for j,(col,c,label) in enumerate([('before','#A7AEB6','Before completion'),('after','#207668','After completion')]):
        ax.bar(x+(j-.5)*.36,g[col],.34,color=c,label=label)
    ax.set_xticks(x,[f'{s}\nn={n}' for s,n in zip(['Ref.']+[str(i) for i in range(1,len(g))],g.sites)])
    ax.set_title(cell)
    ax.set_xlabel('Site-group split')
    ax.set_ylim(0,1)
    ax.grid(axis='y',alpha=.18)
    ax.set_axisbelow(True)
axs[0].set_ylabel('Top-1 hit rate')
f.legend(*axs[0].get_legend_handles_labels(),loc='upper center',ncol=2,frameon=False)
f.subplots_adjust(top=.79,bottom=.23)
figure(f,'enhancer_signal_before_after')
cases=read(R/'topk_cases.tsv')
cases['model']=['K562 magnitude ridge + gene correction (distance)',
                'WTC11 magnitude ridge + gene correction (distance + chromatin)',
                'Transfer prediction: frozen K562 distance magnitude model',
                'Full: Agent + Post']
save(cases,'top20_case_models')
source=(R/'plot_gene_showcase.py').read_text()
source=source.replace('cases = pd.read_csv(out / "topk_cases.tsv", sep="\\t")','cases = pd.read_csv(out / "comparison_1216/top20_case_models_1216.tsv", sep="\\t")')
source=source.replace('ylim=(22, -2.5)','ylim=(22, -3.3)').replace('ax.text(0, -2,','ax.text(0, -2.8,').replace('ax.text(0, -1,','ax.text(0, -1.8,')
source=source.replace('f"{case.model}  |  {case.candidates} candidates  |  {int(case.hits)}/20 overlap", fontsize=9','case.model, fontsize=8)\n    ax.text(0, .6, f"{case.candidates} candidates | {int(case.hits)}/20 overlap | nearest {int(case.nearest)}/20", fontsize=8').replace('ax.text(x, 1, heading','ax.text(x, 1.55, heading').replace('ax.axhline(1.35','ax.axhline(1.85')
source=source.replace('out / f"top20_gene_showcase.{ext}"','out / f"comparison_1216/top20_gene_showcase_1216.{ext}"')
exec(compile(source,'top20_case_render','exec'))
print(q.to_string(index=False))
print(m.to_string(index=False))
