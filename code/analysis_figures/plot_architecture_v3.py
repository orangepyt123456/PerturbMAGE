import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle,Rectangle,Polygon,Ellipse,Arc
import numpy as np
plt.rcParams.update({'pdf.fonttype':42,'svg.fonttype':'none','font.family':'DejaVu Sans'})
fig,ax=plt.subplots(figsize=(16,10))
fig.subplots_adjust(0,0,1,1)
ax.set(xlim=(0,1600),ylim=(1000,0),aspect='equal')
ax.axis('off')
ink='#233646'; blue='#306BA1'; green='#118477'; red='#CB6249'; purple='#795598'; grey='#98ACB6'
def text(x,y,s,size=14,c=ink,b=False,ha='center'):
    ax.text(x,y,s,fontsize=size,color=c,weight='bold' if b else 'normal',ha=ha,va='center')
def line(x,y,u,v,c=ink,w=1.3):
    ax.plot([x,u],[y,v],color=c,lw=w)
def arrow(x,y,u,v,c=ink):
    ax.annotate('',(u,v),(x,y),arrowprops=dict(arrowstyle='-|>',color=c,lw=1.6,mutation_scale=15))
def dot(x,y,r,c,edge='none'):
    ax.add_patch(Circle((x,y),r,fc=c,ec=edge,lw=1.3))
def rect(x,y,w,h,c):
    ax.add_patch(Rectangle((x,y),w,h,fc=c))
def matrix(x,y,n,m,d=15,c='RdBu_r',seed=1):
    rng=np.random.default_rng(seed)
    for a in range(n):
        for b in range(m):
            rect(x+a*d,y+b*d,d-1,d-1,plt.get_cmap(c)(rng.uniform(.12,.88)))
def cells(x,y,c):
    for a,b in [(-31,-13),(2,-26),(31,-7),(-9,6),(18,23),(-30,29)]:
        dot(x+a,y+b,15,c+'32',c)
        dot(x+a+2,y+b-1,7,c+'AC')
def locus(x,y,reg):
    line(x-78,y,x+78,y)
    for a in [-65,-16,42]:
        rect(x+a,y-7,25,14,green if reg and a==-65 else blue if not reg and a==-16 else '#A4B5C1')
    k=x-53 if reg else x-4
    ax.add_patch(Polygon([(k-4,y-52),(k+9,y-52),(k+1,y-36),(k+12,y-36),(k-5,y-12),(k-1,y-29),(k-12,y-29)],fc=red))
    if reg:
        ax.add_patch(Arc((x,y),104,56,theta1=180,theta2=360,color=green,lw=1.5))
    else:
        arrow(x-16,y-13,x+22,y-13,blue)
def graph(x,y):
    pts=[(-56,0),(-27,-31),(12,-19),(52,-30),(40,14),(3,31),(-30,24),(0,0)]
    for a,b in [(0,1),(1,2),(2,3),(2,4),(3,4),(4,5),(5,6),(6,0),(7,1),(7,2),(7,4),(7,6)]:
        line(x+pts[a][0],y+pts[a][1],x+pts[b][0],y+pts[b][1],grey)
    for i,(u,v) in enumerate(pts):dot(x+u,y+v,9,red if i==7 else blue if i in [1,4,6] else '#C7DAEA','white')
def tracks(x,y):
    for j in range(3):
        z=np.linspace(-65,65,131)
        h=sum(a*np.exp(-((z-p)/w)**2) for p,w,a in [(-38+5*j,7,15),(12-4*j,10,8),(44,5,16-j*4)])
        ax.fill_between(x+z,y-6+20*j,y-6+20*j-h,color=[green,'#82BCAF','#426F92'][j])
    line(x-62,y-33,x+48,y-33,grey)
    for a in [-62,48]:line(x+a,y-37,x+a,y-29,grey)
def bars(x,y):
    for i,h in enumerate([20,-29,12,33,-15,-21,9,26]):
        rect(x-65+17*i,y-h,12,h,red if h>0 else blue)
    line(x-71,y,x+72,y)
def heading(y,l,s):
    text(28,y,l,23,ink,True)
    text(63,y,s,17,ink,True,'left')
heading(37,'a','PerturbMAGE   |   Perturbation response modelling')
cells(115,142,blue);cells(262,142,red)
text(115,211,'Control',13);text(262,211,'Perturbed',13)
arrow(335,142,410,142)
matrix(444,98,9,5,18,'Greys')
text(525,211,'RNA measurements')
arrow(639,142,719,142)
matrix(757,105,8,4,19)
text(833,211,'Expression changes')
arrow(937,142,1017,142)
for i in range(6):
    for j in range(3):dot(1060+i*32,110+j*31,10,[blue,blue,blue,blue,'#D6A047',green][i])
text(1140,211,'Split by gene or locus')
for i,(c,s) in enumerate([(blue,'Train'),('#D6A047','Validation'),(green,'Test')]):
    dot(1315,105+i*36,7,c);text(1333,105+i*36,s,13,ink,False,'left')
for reg,y in [(False,444),(True,810)]:
    c=green if reg else blue
    line(25,y-198,1575,y-198,'#D0DBDF',1)
    heading(y-162,'c' if reg else 'b','Regulatory region perturbation' if reg else 'Gene perturbation')
    locus(121,y,reg)
    text(120,y+45,'Noncoding regulatory\nelement–gene pair' if reg else 'Target gene',12 if reg else 13,c,True)
    line(214,y,234,y);line(234,y-71,234,y+71)
    for sign in [-1,1]:arrow(234,y+sign*71,281,y+sign*71)
    text(307,y-119,'Agent',14,c,True)
    text(307,y+26,'Post',14,purple,True)
    (tracks if reg else graph)(405,y-71)
    text(405,y-12,'Distance + chromatin' if reg else 'Gene relationships',12)
    arrow(491,y-71,559,y-71)
    matrix(588,y-104,6,4,17,'RdBu_r',4)
    text(639,y-12,'Training neighbours',12)
    arrow(722,y-71,783,y-71)
    for k,h in enumerate([21,42,15,31,9]):rect(805+k*20,y-48-h,14,h,c)
    text(851,y-12,'Learned weights',12)
    matrix(340,y+48,8,1,16,'Purples',5)
    matrix(340,y+75,8,1,16,'YlGnBu',8)
    text(405,y+118,'DNA 3-mers + gene vector' if reg else 'Gene + context vectors',12)
    arrow(493,y+71,565,y+71)
    ax.add_patch(Polygon([(589,y+37),(683,y+53),(683,y+89),(589,y+105)],fc='#EAE3F1',ec=purple))
    text(634,y+71,'Ridge',13,purple,True)
    arrow(707,y+71,788,y+71)
    matrix(799,y+62,6,1,18,'RdBu_r',7)
    text(853,y+118,'Regression output',12)
    for sign in [-1,1]:
        z=y+sign*71
        line(924,z,977,z);arrow(977,z,1042,y+sign*16)
    dot(1069,y,30,'#F1EDF6',purple);text(1069,y,'Σ',22,purple)
    text(1069,y-55,'Full',15,purple,True)
    text(1088,y+74,'Weighted fusion',12)
    text(1088,y+102,'Validation' if reg else 'Nested cross-validation',11,purple)
    arrow(1114,y,1198,y)
    if reg:
        for j,(gene,w) in enumerate([('g₃',117),('g₁',87),('g₄',51),('g₂',24)]):
            text(1238,y-49+31*j,gene,13);rect(1260,y-58+31*j,w,17,green)
        text(1308,y+90,'Rank by |log₂FC|',13)
        text(1487,y-22,'Top-K',16,c,True);text(1487,y+12,'overlap',13)
    else:
        bars(1300,y)
        text(1300,y+90,'RNA response',13)
        text(1487,y-22,'DE20',16,c,True);text(1487,y+12,'nMSE',13)
    arrow(1392,y,1430,y)
text(800,979,'Illustrative profiles   •   Models fitted separately within each cell background',11,'#536979')
for ext in ['svg','pdf','png']:
    fig.savefig('PerturbMAGE_architecture_v3.'+ext,dpi=300)
fig.savefig('preview_v3.png',dpi=70)


