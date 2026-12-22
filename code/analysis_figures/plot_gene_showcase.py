from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

out = Path("result")
genes = pd.read_csv(out / "top20_gene_showcase.tsv", sep="\t")
cases = pd.read_csv(out / "topk_cases.tsv", sep="\t")
plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42})
fig, axes = plt.subplots(2, 2, figsize=(12, 14))
for index, (ax, case) in enumerate(zip(axes.flat, cases.itertuples()), start=1):
    rows = genes[genes.element.eq(case.element)].sort_values("rank")
    assert len(rows) == 20
    assert rows.observed_overlap.sum() == rows.predicted_overlap.sum() == case.hits
    ax.set(xlim=(0, 1), ylim=(22, -2.5))
    ax.axis("off")
    ax.text(0, -2, f"{chr(64 + index)}   {case.element}", fontsize=15, weight="bold")
    ax.text(0, -1, case.case, fontsize=10)
    ax.text(0, 0, f"{case.model}  |  {case.candidates} candidates  |  {int(case.hits)}/20 overlap", fontsize=9)
    for x, heading in [(0.13, "Observed"), (0.59, "Predicted")]:
        ax.text(x, 1, heading, fontsize=10, weight="bold")
    ax.axhline(1.35, color="#C4CBD0", lw=.7)
    for row in rows.itertuples():
        y = row.rank + 1.25
        ax.text(.055, y, str(row.rank), ha="right", va="center", color="#53606A", fontsize=8)
        for x, gene, hit in [(0.13, row.observed_gene, row.observed_overlap), (0.59, row.predicted_gene, row.predicted_overlap)]:
            ax.text(x, y, gene, va="center", fontsize=8.5, color="#006B68" if hit else "#263238", weight="bold" if hit else "normal")
        if row.rank % 5 == 0 and row.rank < 20:
            ax.axhline(y + .5, color="#E2E7EA", lw=.5)
fig.text(.06, .019, "Teal   Gene appears in both Top-20 lists", color="#006B68", fontsize=10)
fig.subplots_adjust(left=.06, right=.98, top=.96, bottom=.045, wspace=.16, hspace=.15)
for ext in ("png", "pdf"):
    fig.savefig(out / f"top20_gene_showcase.{ext}", dpi=300)
