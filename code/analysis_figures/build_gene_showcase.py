import pandas as pd
from pathlib import Path
from html import escape
o=Path("result")
def read(f): return pd.read_csv(f,sep="\t")
e=read("enh/top20_cases/example_gene_lists.tsv.gz")
s=read("sil/results_archive/bulk_case_predictions.tsv.gz")
i=read("ins/model_v1/predictions.tsv.gz")
names=pd.concat([e[["gene_id_standard","symbol"]],s[["gene_id_standard","gene_symbol"]].rename(columns={"gene_symbol":"symbol"})]).dropna().drop_duplicates("gene_id_standard").set_index("gene_id_standard").symbol
cases=read(o/"topk_cases.tsv")
report=["# 四类元件 Top-20 基因榜单","粗体表示两张榜单都出现的基因。实测按表达变化绝对值排序。"]
tables=[]
for a in cases.itertuples():
    if a.element in ("Enhancer","Promoter"):
        d=e[e.region.eq(a.case.split()[1]) & e.cell.eq(a.case.split()[0])].copy()
        real=d.sort_values("abs_effect_rank").head(20)
        pred=d.sort_values("selected_rank").head(20)
        score="selected"
    else:
        d=(s[s.target.eq(a.case)] if a.element=="Silencer" else i[i.region.eq(a.case.split()[1]) & i.cell.eq("WTC11") & i.split.eq("reference")]).copy()
        score="selected" if a.element=="Silencer" else "Full"
        real=d.sort_values("target_effect",key=lambda x:x.abs(),ascending=False).head(20)
        pred=d.sort_values(score,key=lambda x:x.abs(),ascending=False).head(20)
    overlap=set(real.gene_id_standard)&set(pred.gene_id_standard)
    assert len(real)==len(pred)==20 and len(overlap)==a.hits,(a.case,len(overlap),a.hits)
    report += [f"## {a.element} · {a.case}",f"{a.model} · 候选 {a.candidates} · 重合 {len(overlap)}/20 · 最近基因 {int(a.nearest)}/20","| 名次 | 实测基因 | 实测 log2FC | 预测基因 | 模型得分 |","|---:|---|---:|---|---:|"]
    for j,(r,t) in enumerate(zip(real.itertuples(),pred.itertuples()),1):
        def name(x):
            g=x.gene_id_standard
            xname=getattr(x,"symbol",getattr(x,"gene_symbol",names.get(g,g)))
            xname=g if pd.isna(xname) else xname
            return f"**{xname}**" if g in overlap else xname
        report.append(f"| {j} | {name(r)} | {r.target_effect:.4f} | {name(t)} | {getattr(t,score):.4f} |")
        tables.append([a.element,a.case,j,name(r).strip("*"),r.gene_id_standard,r.target_effect,r.gene_id_standard in overlap,name(t).strip("*"),t.gene_id_standard,getattr(t,score),t.gene_id_standard in overlap])
(o/"top20_gene_showcase.md").write_text("\n\n".join(report[:2])+"\n\n"+"\n".join(("\n"+r if r.startswith("## ") or r.startswith("| 名次") else r) for r in report[2:])+"\n",encoding="utf-8")
pd.DataFrame(tables,columns=["element","case","rank","observed_gene","observed_id","observed_log2FC","observed_overlap","predicted_gene","predicted_id","predicted_score","predicted_overlap"]).to_csv(o/"top20_gene_showcase.tsv",sep="\t",index=False)
