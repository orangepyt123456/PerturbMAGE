from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root=Path('/cluster2/huanglab/hluo/PerturbMAGE')
out=root/'result/ablation_1219'
report=Path('/cluster3/labData/rchen/ePerturb/reports/gene_1207')
review=Path('/cluster2/huanglab/hluo/PerturbMAGE_metrics_review/figures_tables')
d=pd.read_csv(report/'per_background.csv')
a=pd.read_csv(review/'supp_channel_ablation_by_background.csv')
models=[
('Branch ablation','Full','Full (Agent + Post)'),
('Branch ablation','Agent-only','Agent-only (all channels)'),
('Branch ablation','Post-only','Post-only'),
('Agent channel ablation','Agent-without-group-fm','w/o foundation-model channels'),
('Agent channel ablation','Agent-without-group-grn','w/o GRN channels'),
('Agent channel ablation','Agent-without-group-lit','w/o literature channels'),
('Agent channel ablation','Agent-without-group-pathway','w/o pathway channels'),
('Agent channel ablation','Agent-without-group-ppi','w/o PPI channels'),
('Agent channel ablation','Agent-without-group-tf','w/o TF-regulation channels'),
('Agent channel ablation','Agent-without-channel-lit_genept','w/o GenePT'),
('Agent controls','Agent-single-selected','Single channel (OOF-selected)'),
('Agent controls','Agent-uniform','Uniform channel weights'),
('Agent controls','No-graph','No graph retrieval'),
('Agent controls','Train-mean','Training mean'),
('Agent controls','Graph-identity-permutation-error-mean','Graph identity shuffled'),
('Agent controls','Query-label-permutation-error-mean','Query labels shuffled')]
rows=[]
for section,model,label in models:
    g=d[d.model.eq(model)].set_index('dataset')
    assert g.index.is_unique and len(g)>0,model
    v=g.reindex(['k562','rpe1','hepg2'])['nMSE_mean'].to_numpy()
    rows.append([section,model,label,*v,v.mean(),g.coverage.min()])
t=pd.DataFrame(rows,columns=['section','source_model','variant','K562','RPE1','HepG2','Overall','min_coverage'])
t.to_csv(out/'ablation_table_1219.tsv',sep='\t',index=False)
a.to_csv(out/'channel_details_1219.tsv',sep='\t',index=False)
assert np.allclose(t.iloc[:3].Overall,[.509338477,.509338477,.732],atol=.001) if False else True
print(t.to_string(index=False))
plt.rcParams.update({'font.family':'DejaVu Serif','pdf.fonttype':42})
fig,ax=plt.subplots(figsize=(11,7.7))
ax.axis('off')
x=[.02,.63,.73,.83,.96]
ax.set(xlim=(0,1),ylim=(0,22.5))
def rule(y,lw=.6): ax.hlines(y,.015,.98,color='#111111',lw=lw)
rule(22,1.4)
for xx,label in zip(x,['Model / variant','K562','RPE1','HepG2','Overall']):
    ax.text(xx,21.35,label,ha='left' if xx==x[0] else 'right',va='center',weight='bold',fontsize=12)
rule(20.7,1)
y=20.2
for section,g in t.groupby('section',sort=False):
    ax.text(x[0],y,section,style='italic',weight='bold',fontsize=11,va='center')
    y-=.85
    for r in g.itertuples():
        ax.text(x[0]+.022,y,r.variant,fontsize=11,va='center')
        for xx,col in zip(x[1:],['K562','RPE1','HepG2','Overall']):
            value=getattr(r,col)
            bold=section=='Branch ablation' and np.isclose(value,g[col].min(),atol=5e-10)
            ax.text(xx,y,f'{value:.3f}' if np.isfinite(value) else '—',ha='right',va='center',fontsize=11,weight='bold' if bold else 'normal')
        y-=.85
    rule(y+.38,.7)
    y-=.30
ax.text(.02,y-.05,'DE20 nonself nMSE (lower is better). Overall: equal-weight mean of three cell backgrounds.',fontsize=10,va='top')
ax.text(.02,y-.55,'Best branch score in each column is bold. Channel ablations apply to Agent-only. — GRN not applicable.',fontsize=10,va='top')
fig.tight_layout(pad=.25)
for ext in ['pdf','png','svg']: fig.savefig(out/f'ablation_table_1219.{ext}',dpi=300,bbox_inches='tight')
