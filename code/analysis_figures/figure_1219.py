from pathlib import Path
import json,numpy as np,pandas as pd,matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
p=Path('../paper')
data=pd.read_csv(p/'context_1219.csv')
nn=pd.read_csv(p/'neighbors_1219.csv')
base=Path('/cluster3/labData/rchen/ePerturb/data/processed/benchmarks/gene_1207/datasets')
ink='#203445';teal='#006D70';orange='#C55226';grey='#8497AA'
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.65,'axes.edgecolor':ink,'text.color':ink,'axes.labelcolor':ink,'xtick.color':ink,'ytick.color':ink,'xtick.labelsize':7,'ytick.labelsize':7,'pdf.fonttype':42,'svg.fonttype':'none'})
for query,neighbor,cells in [('UHRF1','DNMT1',['HepG2']),('ZBTB17','MYC',['RPE1','HepG2'])]:
 n=len(cells)
 fig,axs=plt.subplots(n,3,figsize=(9.6,3.65+2.93*(n-1)),squeeze=False)
 fig.subplots_adjust(left=.076,right=.978,bottom=.65/fig.get_figheight(),top=1-.99/fig.get_figheight(),wspace=.47,hspace=.46)
 fig.text(.025,1-.21/fig.get_figheight(),query+'  /  '+neighbor,fontsize=13,weight='bold',va='center')
 fig.text(.975,1-.21/fig.get_figheight(),f'Held-out perturbation: {query}     |     Nearest STRING neighbor: {neighbor}',ha='right',va='center',fontsize=8.5)
 fig.add_artist(Line2D([.025,.975],[1-.39/fig.get_figheight()]*2,transform=fig.transFigure,color='#B6C6CE',lw=.75))
 for row,cell in enumerate(cells):
  a,b,c=axs[row];d=base/cell.lower()
  sub=data[(data.cell==cell.lower())&data['query'].eq(query+'+ctrl')]
  t=sub.iloc[0];q=np.load(d/'truth_all.npz')
  y=dict(zip(q['conditions'].astype(str),q['mean_logrna']-np.load(d/'control_mean.npy')))
  genes=q['gene_names'].astype(str)
  mask=~np.isin(genes,[query,neighbor])
  de=np.isin(np.arange(len(genes)),json.loads((d/'degs_all.json').read_text())[t['query']]['nonself'])&mask
  x,z=y[t['query']],y[t.train]
  for sel,r in [(mask,t.r_all_excluding_both),(de,t.r)]:
   assert np.isclose(np.corrcoef(x[sel],z[sel])[0,1],r)
  pd.DataFrame(dict(gene=genes[mask],query=x[mask],neighbor=z[mask],DE=de[mask])).to_csv(f'{query}_{cell}_genes_1219.csv',index=False)
  for j,(ax,label) in enumerate(zip([a,b,c],['Measured responses','Training library','STRING ablation'])):
   ax.text(-.19,1.14,'abcdef'[3*row+j],transform=ax.transAxes,fontsize=12,weight='bold')
   ax.text(.5,1.14,label,ha='center',transform=ax.transAxes,weight='bold',fontsize=9)
   ax.xaxis.set_major_locator(MaxNLocator(4))
  a.scatter(x[mask],z[mask],s=4,c=grey,alpha=.36,lw=0,rasterized=True)
  a.scatter(x[de],z[de],s=16,c="#3659A3",edgecolor='white',lw=.35)
  a.set(xlabel=query+' perturbation  (Δ log RNA)',ylabel=neighbor+' perturbation  (Δ log RNA)')
  if query=='ZBTB17':a.set_ylim(bottom=a.get_ylim()[0]-.35)
  a.text(.03,.96,cell,transform=a.transAxes,weight='bold',va='top',bbox=dict(fc='white',ec='none',pad=1))
  a.text(.97,.04,f'Panel   r = {t.r_all_excluding_both:.3f}\nDE ({de.sum()})   r = {t.r:.3f}',transform=a.transAxes,ha='right',va='bottom',fontsize=7.5,bbox=dict(fc='white',ec='none',alpha=.92))
  names=json.loads((d/'conditions.json').read_text())
  for k,u in enumerate(sub.itertuples(index=False,name=None)):
   seed=u[1];v=sub.iloc[k]
   check=nn[(nn.dataset==cell.lower())&(nn.split_seed==seed)&(nn.condition==t['query'])&(nn.channel=='ppi_string')]
   assert len(check)==1 and check.iloc[0].neighbor==t.train and check.iloc[0].ties==1
   tr=[names[h] for h in json.loads((d/f'split_{seed}.json').read_text())['train_idx']]
   def unit(X):
    X=X-X.mean(axis=-1,keepdims=True)
    return X/np.linalg.norm(X,axis=-1,keepdims=True)
   rs=unit(np.stack([y[j][mask] for j in tr]))@unit(x[mask])
   assert 1+(rs>rs[tr.index(t.train)]).sum()==v['rank']
   pd.DataFrame(dict(train=tr,r=rs)).to_csv(f'{query}_{cell}_{seed}_1219.csv',index=False)
   if k==0:
    b.hist(rs,bins=np.linspace(-1,1,41),color='#A8BCCB',edgecolor='white',lw=.45)
    b.axvline(t.r_all_excluding_both,ymax=.80,color=teal,lw=1.6)
    b.set(xlim=(-1,1),xlabel='Response correlation (Pearson r)',ylabel='Training perturbations')
    b.set_ylim(0,b.get_ylim()[1]*1.32)
    b.text(.04,.96,f'{neighbor} rank: {int(v["rank"])}/{len(rs)}\nSplit {seed}',transform=b.transAxes,va='top',color=teal,fontsize=7.6,bbox=dict(fc='white',ec='none',alpha=.95))
   c.plot([v.agent,v.no_STRING],[-k,-k],color='#A8BAC6',lw=2)
   for value,color,mark in [(v.agent,teal,'o'),(v.no_STRING,orange,'D')]:
    c.plot(value,-k,marker=mark,color=color,ms=5)
    c.annotate(f'{value:.3f}',(value,-k),xytext=(0,8 if mark=='o' else -14),textcoords='offset points',ha='center',fontsize=7.5,color=color,bbox=dict(fc='white',ec='none',pad=.4))
  c.set(yticks=-np.arange(len(sub)),yticklabels=sub.split.astype(str),ylim=(-1.55,.55) if len(sub)>1 else (-1,1),xlim=(.5,1.3) if n==1 else (0,4.05),xlabel='DE20 nonself nMSE (lower is better)')
  c.axvline(1,color=grey,ls='--',lw=.8,zorder=0)
  c.set_ylabel('Split')
 handles=[Line2D([],[],marker=m,color=col,ls=ls,label=lab,ms=5,lw=1) for m,col,ls,lab in [('o',grey,'','Output panel'),('o','#3659A3','','Query DE genes'),('',teal,'-','Neighbor r'),('o',teal,'','Agent'),('D',orange,'','Agent without STRING'),('',grey,'--','No change')]]
 fig.legend(handles=handles,loc='lower center',ncol=6,frameon=False,fontsize=7.5)
 for ext in ['png','pdf','svg']:
  fig.savefig(f'{query}_{neighbor}_1219.'+ext,dpi=450)
 fig.savefig(f'{query}_preview_1219.png',dpi=102)
