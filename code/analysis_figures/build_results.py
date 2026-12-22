from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

out=Path("result")
def read(p): return pd.read_csv(p,sep="\t")
def save(d,n): d.to_csv(out/(n+".tsv"),sep="\t",index=False)
e=read("enh/top20_cases/examples.tsv")
p=read("pro/three_routes_v1/ranking_panel_scores.tsv.gz")
s=read("sil/results_archive/bulk_case_topk.tsv")
i=read("ins/model_v1/top20_cases.tsv")
rows=[]
def add(element,case,model,k,n,h,b,r,source):
    rows.append(dict(element=element,case=case,model=model,K=k,candidates=n,hits=h,nearest=b,random_expected=r,source=source))
a=e[e.category.eq("H3K27ac_candidate")].sort_values(["delta","excess","x"],ascending=False).iloc[0]
add("Enhancer",a.cell+" "+a.region,"Enhanced ranking",20,a.n,a.x,a.y,a.random,"enh/top20_cases/examples.tsv")
a=e[e.category.eq("promoter")].sort_values(["delta","detected","x"],ascending=False).iloc[0]
add("Promoter",a.cell+" "+a.region,"Enhanced ranking",20,a.n,a.x,a.y,a.random,"enh/top20_cases/examples.tsv")
ss=s.pivot(index=["target","candidates","k","random_expected"],columns="model",values="hits").reset_index()
a=ss[ss.k.eq(20)&ss.candidates.gt(20)].sort_values("selected",ascending=False).iloc[0]
add("Silencer",a.target,"Transferred model",a.k,a.candidates,a.selected,a.nearest,a.random_expected,"sil/results_archive/bulk_case_topk.tsv")
ii=i.pivot(index=["cell","split","region","n","random_expected"],columns="method",values="hits").reset_index()
a=ii.assign(gain=ii.Full-ii.nearest).sort_values(["gain","Full"],ascending=False).iloc[0]
add("Insulator",f"{a.cell} {a.region} ({a.split})","Full",20,a.n,a.Full,a.nearest,a.random_expected,"ins/model_v1/top20_cases.tsv")
cases=pd.DataFrame(rows)
save(cases,"topk_cases")
q=read("enh/delivery_5_8/internal_metrics.tsv")
q=q[q.k.eq(1)&q.model.isin(["after","distance"])]
q=q.pivot(index=["cell","split","size"],columns="model",values="mean").reset_index()
pr=p[(p.axis=="within_region")&(p.k==1)&(p.split=="reference")&p.method.isin(["Full","nearest"])]
pr=pr.groupby(["cell","method"]).hit.agg(["size","mean"]).reset_index()
ir=read("ins/model_v1/topk_summary.tsv")
ir=ir[(ir.k==1)&(ir.split=="reference")&ir.method.isin(["Full","nearest"])]
scores=[]
for cell in ["K562","WTC11"]:
    t=q[q.cell.eq(cell)]
    scores.append(["Enhancer",cell,"Full*","Existing splits (mean)",int(t["size"].min()),int(t["size"].max()),t.after.mean(),t.distance.mean()])
    for el,t in [("Promoter",pr),("Insulator",ir)]:
        v=t[t.cell.eq(cell)].set_index("method")
        scores.append([el,cell,"Full","Reference",int(v.loc["Full","size"]),int(v.loc["Full","size"]),v.loc["Full","mean"],v.loc["nearest","mean"]])
scores=pd.DataFrame(scores,columns=["element","cell","route","evaluation","min_regions","max_regions","model","distance"])
save(scores,"top1_overview")
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"pdf.fonttype":42,"axes.spines.top":False,"axes.spines.right":False})
def plot(frame,x,model,baseline,labels,xlabel,name,random=None):
    fig,ax=plt.subplots(figsize=(8,3.7))
    y=np.arange(len(frame))
    ax.barh(y-.17,frame[model],.32,color="#276678",label="Model")
    ax.barh(y+.17,frame[baseline],.32,color="#A7ADB4",label="Distance baseline")
    if random: ax.scatter(frame[random],y,marker="|",s=95,color="#9B5325",label="Random expectation")
    ax.set_yticks(y,labels);ax.invert_yaxis();ax.set_xlim(0,x);ax.set_xlabel(xlabel)
    ax.grid(axis="x",alpha=.2);ax.set_axisbelow(True);ax.legend(frameon=False,loc="lower center",bbox_to_anchor=(.5,1),ncol=3)
    fig.tight_layout()
    for ext in ["pdf","png"]: fig.savefig(out/(name+"."+ext),dpi=300)
    plt.close(fig)
plot(scores,1,"model","distance",[f"{r.element} · {r.cell} · {r.route}" for r in scores.itertuples()],"Top-1 hit rate","top1_overview")
plot(cases,20,"hits","nearest",[f"{r.element} · {r.model} (n={r.candidates})" for r in cases.itertuples()],"Top-20 overlap (genes)","topk_cases","random_expected")
