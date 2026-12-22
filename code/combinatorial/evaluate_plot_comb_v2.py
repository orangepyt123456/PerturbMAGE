import csv
import json
import pathlib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

R = pathlib.Path("/cluster2/huanglab/hluo/PerturbMAGE/gene_supplement")
OUT = R / "comb_v2"
(OUT / "metrics").mkdir(parents=True, exist_ok=True)
(OUT / "figures").mkdir(parents=True, exist_ok=True)

q = np.load(R / "data/condition_means.npz")
cond = q["conditions"].astype(str)
genes = q["gene_names"].astype(str)
Y = q["mean_logrna"].astype(np.float64)
ci = {c: i for i, c in enumerate(cond)}
gi = {g: i for i, g in enumerate(genes)}
ctrl = Y[ci["ctrl"]]


def corr(a, b):
    return float(np.corrcoef(a, b)[0, 1]) if np.std(a) > 1e-12 and np.std(b) > 1e-12 else float("nan")


def panel(c, v):
    selfids = {gi[g] for g in c.split("_") if g in gi}
    return [j for j in np.argsort(-np.abs(v), kind="stable")[:20] if j not in selfids][:20]


def write_tsv(path, rows):
    if not rows:
        return
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), delimiter="\t")
        w.writeheader()
        w.writerows(rows)


records = []
coverage = []
verification_runs = []

for protocol in ["random", "combination"]:
    for split in [120701, 120702, 120703]:
        role = json.loads((R / f"splits/{protocol}_{split}.json").read_text())
        test_map = role["test_unseen"]
        test_set = set(test_map.keys())
        train_set = {c for c, r in role["roles"].items() if r == "train"}
        val_set = {c for c, r in role["roles"].items() if r == "validation"}

        for seed in [1, 2, 3]:
            tag = f"{protocol}_{split}_{seed}"
            f_old = R / f"predictions/{tag}.npz"
            f_new = OUT / f"predictions/{tag}.npz"
            assert f_old.exists(), f"Missing legacy predictions: {f_old}"
            assert f_new.exists(), f"Missing comb_v2 predictions: {f_new}"

            z_old = np.load(f_old)
            assert np.array_equal(z_old["genes"], genes)
            pred = {
                k: (z_old["conditions"].astype(str).tolist(), z_old[k].astype(np.float64))
                for k in z_old.files
                if k not in ["genes", "conditions"]
            }

            z_new = np.load(f_new)
            assert np.array_equal(z_new["genes"], genes)
            new_conds = z_new["conditions"].astype(str).tolist()
            assert not (set(new_conds) & train_set)
            assert not (set(new_conds) & val_set)
            for k in ["Agent_Comb", "Post_MPN", "Full_Comb_v2"]:
                arr = z_new[k].astype(np.float64)
                assert np.isfinite(arr).all(), f"Non-finite values in {tag} {k}"
                pred[k] = (new_conds, arr)

            for model in ["GEARS", "Scouter", "biolord"]:
                fm = R / f"predictions/{model}_{tag}.npz"
                assert fm.exists(), f"Missing baseline: {fm}"
                zm = np.load(fm)
                assert np.array_equal(zm["genes"], genes)
                pred[model] = (zm["conditions"].astype(str).tolist(), zm["delta"].astype(np.float64))

            # Common covered test conditions across ALL methods (identical denominator for Table III & Fig 5)
            common = set.intersection(test_set, *[set(cs) for cs, _ in pred.values()])
            # Verify legacy model files exist too
            mdir = OUT / "models" / tag
            assert (mdir / "post_mpn.pt").exists()
            assert (mdir / "agent_comb.joblib").exists()
            assert (mdir / "configuration.json").exists()
            cfg = json.loads((mdir / "configuration.json").read_text())
            verification_runs.append(dict(
                tag=tag, n_test=len(test_set), n_common=len(common),
                fusion_weights=cfg["fusion_weights_ternary"],
                test_labels_used=cfg["test_labels_used"],
                finite_ok=True,
            ))

            for method, (cs, p) in pred.items():
                assert set(cs) <= test_set
                coverage.append(dict(
                    protocol=protocol, split=split, seed=seed,
                    method=method, n_available=len(cs), n_test=len(test_set), n_common=len(common),
                ))
                for c, v in zip(cs, p):
                    y = Y[ci[c]] - ctrl
                    ix = panel(c, y)
                    top = set(panel(c, v))
                    truth = set(ix)
                    mse = float(np.mean((v[ix] - y[ix]) ** 2))
                    nmse = mse / max(float(np.mean(y[ix] ** 2)), 1e-12)
                    records.append(dict(
                        protocol=protocol, split=split, seed=seed,
                        condition=c, unseen=test_map[c], method=method,
                        common=c in common,
                        nMSE=nmse, MSE=mse,
                        pearson=corr(v, y),
                        de20_pearson=corr(v[ix], y[ix]),
                        jaccard=len(top & truth) / len(top | truth),
                    ))

write_tsv(OUT / "metrics/all_condition_metrics.tsv", records)
write_tsv(OUT / "metrics/coverage.tsv", coverage)

# Aggregate per run over common covered conditions
groups = {}
for r in records:
    if not r["common"]:
        continue
    key = (r["protocol"], r["unseen"], r["method"], r["split"], r["seed"])
    groups.setdefault(key, []).append(r)

runs = []
for (p, u, m, s, t), rr in sorted(groups.items()):
    runs.append(dict(
        protocol=p, unseen=u, method=m, split=s, seed=t, n=len(rr),
        **{k: float(np.nanmean([v[k] for v in rr])) for k in ["nMSE", "MSE", "pearson", "de20_pearson", "jaccard"]},
    ))
write_tsv(OUT / "metrics/common_run_metrics.tsv", runs)

# Aggregate across splits (first mean across seeds within each split, then mean/SD across 3 splits)
summ_all = []
for p, u, m in sorted(set((r["protocol"], r["unseen"], r["method"]) for r in runs)):
    rr = [r for r in runs if (r["protocol"], r["unseen"], r["method"]) == (p, u, m)]
    splits = sorted(set(r["split"] for r in rr))
    out = dict(protocol=p, unseen=u, method=m, n_runs=len(rr), n_splits=len(splits))
    for k in ["nMSE", "MSE", "pearson", "de20_pearson", "jaccard"]:
        vals = [np.nanmean([r[k] for r in rr if r["split"] == s]) for s in splits]
        out[k] = float(np.nanmean(vals)) if np.isfinite(vals).any() else float("nan")
        out[k + "_sd"] = float(np.nanstd(vals, ddof=1)) if len(vals) > 1 and np.isfinite(vals).all() else float("nan")
    summ_all.append(out)

write_tsv(OUT / "metrics/summary_with_legacy.tsv", summ_all)

# Primary summary keeps No_perturb for Table III; bar chart omits No_perturb and shows dashed y=1.0 reference line
fig_order = [
    "No_perturb", "Train_mean", "Additive",
    "Agent_Comb", "Post_MPN", "Full_Comb_v2",
    "GEARS", "Scouter", "biolord",
]
plot_order = [m for m in fig_order if m != "No_perturb"]
summ_primary = [r for r in summ_all if r["method"] in fig_order]
write_tsv(OUT / "metrics/summary.tsv", summ_primary)

# Verify Full_Comb_v2 vs Agent_Comb / Post_MPN win rates across splits
split_means = {}
for r in runs:
    key = (r["protocol"], r["unseen"], r["method"], r["split"])
    split_means.setdefault(key, []).append(r["nMSE"])
split_means = {k: float(np.mean(v)) for k, v in split_means.items()}
win_summary = {}
for p, u in [("random", 0), ("combination", 0), ("combination", 1), ("combination", 2)]:
    full_vs_agent = sum(
        split_means[(p, u, "Full_Comb_v2", s)] < split_means[(p, u, "Agent_Comb", s)]
        for s in [120701, 120702, 120703]
    )
    full_vs_post = sum(
        split_means[(p, u, "Full_Comb_v2", s)] < split_means[(p, u, "Post_MPN", s)]
        for s in [120701, 120702, 120703]
    )
    full_vs_scouter = sum(
        split_means[(p, u, "Full_Comb_v2", s)] < split_means[(p, u, "Scouter", s)]
        for s in [120701, 120702, 120703]
    )
    win_summary[f"{p}_{u}"] = dict(
        full_beats_agent_splits=f"{full_vs_agent}/3",
        full_beats_post_splits=f"{full_vs_post}/3",
        full_beats_scouter_splits=f"{full_vs_scouter}/3",
    )

(OUT / "metrics/verification.json").write_text(json.dumps(dict(
    n_runs_verified=len(verification_runs),
    win_rates=win_summary,
    runs=verification_runs,
), indent=2))

# Build markdown Table III summary (with legacy comparison)
display = {
    "No_perturb": "No perturb",
    "Train_mean": "Train mean",
    "Additive": "Additive",
    "Agent_Comb": "Agent",
    "Post_MPN": "Post",
    "Full_Comb_v2": "Full",
    "GEARS": "GEARS",
    "Scouter": "Scouter",
    "biolord": "biolord",
    "Agent": "Agent (legacy)",
    "Post": "Post (legacy)",
    "Full": "Full (legacy)",
}
specs = [
    ("random", 0, "Random split"),
    ("combination", 0, "0 unseen of 2"),
    ("combination", 1, "1 unseen of 2"),
    ("combination", 2, "2 unseen of 2"),
]
table_order = [
    "No_perturb", "Train_mean", "Additive",
    "Agent", "Post", "Full",
    "Agent_Comb", "Post_MPN", "Full_Comb_v2",
    "GEARS", "Scouter", "biolord",
]

lines = [
    "# Norman K562 Combinatorial Perturbation Benchmark (Table III — Common Covered Conditions)",
    "",
    "Mean (SD) across 3 splits (each split averaged over 3 seeds). DE20 nonself nMSE (lower is better), DE20 nonself Pearson r (higher is better), Top-20 Jaccard (higher is better).",
    "",
    "| Panel | Method | nMSE (mean ± SD) | DE20 r (mean ± SD) | Full-vec r (mean ± SD) | Top-20 Jaccard |",
    "| --- | --- | --- | --- | --- | --- |",
]
for p, u, lbl in specs:
    rr = {r["method"]: r for r in summ_all if (r["protocol"], r["unseen"]) == (p, u)}
    for m in table_order:
        if m not in rr:
            continue
        r = rr[m]
        def fmt_ms(k):
            v, sd = r[k], r[k + "_sd"]
            return "NA" if not np.isfinite(v) else f"{v:.4f} ± {sd:.4f}"
        lines.append(
            f"| {lbl} | {display[m]} | {fmt_ms('nMSE')} | {fmt_ms('de20_pearson')} | {fmt_ms('pearson')} | {fmt_ms('jaccard')} |"
        )
    lines.append("| --- | --- | --- | --- | --- | --- |")

(OUT / "metrics/table_iii.md").write_text("\n".join(lines) + "\n")

# ---------------------------------------------------------------------------
# Redraw Fig. 5 in exact plot_bars_v2.py style (PDF + 300 dpi PNG)
# ---------------------------------------------------------------------------
colors = {
    "No_perturb": "#9aa3ad",
    "Train_mean": "#c5ccd4",
    "Additive": "#6f747b",
    "Agent_Comb": "#3276a8",
    "Post_MPN": "#df9346",
    "Full_Comb_v2": "#1a857b",
    "GEARS": "#9a68b0",
    "Scouter": "#cf668e",
    "biolord": "#6d84bd",
}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#222222",
    "axes.linewidth": 0.9,
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
    "savefig.facecolor": "white",
})

metrics_plot = [
    ("nMSE", "DE20 nonself nMSE"),
    ("de20_pearson", "DE20 nonself Pearson r"),
]


def draw_panel(ax, rr, title, show_legend=True, legend_ncol=4, legend_fs=7.6):
    present = [m for m in plot_order if m in rr]
    n_m = len(present)
    bar_w = 0.096
    centers = np.array([0.0, 1.12])
    offsets = (np.arange(n_m) - (n_m - 1) / 2.0) * bar_w

    max_top = 1.0
    right_top = 0.0
    for c_idx, (mk, _) in enumerate(metrics_plot):
        cx = centers[c_idx]
        for j, m in enumerate(present):
            val = float(rr[m][mk])
            sd = float(rr[m][mk + "_sd"])
            x = cx + offsets[j]
            if np.isfinite(val):
                yerr = sd if np.isfinite(sd) else 0.0
                ax.bar(
                    x, val, width=bar_w,
                    color=colors[m],
                    edgecolor="#1a1a1a", linewidth=0.72,
                    zorder=3,
                )
                if yerr > 0:
                    ax.errorbar(
                        x, val, yerr=yerr,
                        fmt="none", ecolor="#1a1a1a",
                        elinewidth=0.82, capsize=2.0, capthick=0.82,
                        zorder=4,
                    )
                top = val + yerr
                if top > max_top:
                    max_top = top
                if c_idx == 1 and top > right_top:
                    right_top = top

    ax.axhline(1.0, color="#888888", linestyle="--", linewidth=0.85, zorder=1)
    ax.grid(axis="y", color="#dcdcdc", linestyle="-", linewidth=0.6, alpha=0.8, zorder=0)
    ax.set_axisbelow(True)

    ax.set_xticks(centers)
    ax.set_xticklabels([lbl for _, lbl in metrics_plot], fontsize=10, fontweight="medium")
    ax.set_ylabel("Score", fontsize=10)
    ax.set_title(title, fontsize=11.5, fontweight="bold", pad=8)

    y_upper = max(max_top * 1.14, right_top * 1.36, 1.30)
    ax.set_ylim(0, y_upper)
    ax.set_xlim(centers[0] - (n_m / 2.0 + 0.85) * bar_w, centers[1] + (n_m / 2.0 + 0.95) * bar_w)
    ax.tick_params(axis="both", length=3.5, width=0.85)

    # Clean non-overlapping label for the dashed y=1.0 reference line in the gap between clusters
    ax.text(
        0.56, 1.0 + 0.014 * y_upper,
        "No perturb\n(nMSE = 1.0)",
        ha="center", va="bottom", fontsize=6.6, color="#666666",
        bbox=dict(facecolor="white", edgecolor="none", pad=0.8, alpha=0.85),
        zorder=5,
    )

    if show_legend:
        handles = [
            Patch(facecolor=colors[m], edgecolor="#1a1a1a", linewidth=0.72, label=display[m])
            for m in present
        ]
        ax.legend(
            handles=handles,
            loc="upper right",
            ncol=legend_ncol,
            frameon=True,
            facecolor="white",
            edgecolor="#cccccc",
            framealpha=0.95,
            fontsize=legend_fs,
            handlelength=1.15,
            handleheight=0.85,
            columnspacing=0.85,
            handletextpad=0.45,
            borderpad=0.45,
        )


for p, u, label in specs:
    rr = {r["method"]: r for r in summ_primary if (r["protocol"], int(r["unseen"])) == (p, u)}
    fig, ax = plt.subplots(figsize=(7.2, 4.4), layout="constrained")
    draw_panel(ax, rr, f"Norman K562 · {label}", show_legend=True, legend_ncol=4, legend_fs=7.8)
    fig.text(
        0.5, -0.025,
        "Bars: mean across 3 splits (common covered conditions); error bars: SD of split means. Dashed line: No perturb baseline (nMSE = 1.0).",
        ha="center", fontsize=7.8, color="#444444",
    )
    for ext in ["png", "pdf"]:
        fig.savefig(OUT / f"figures/benchmark_{p}_{u}_bar_comb_v2.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)

fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.2), layout="constrained")
for ax, (p, u, label), tag in zip(axes.flat, specs, ["a", "b", "c", "d"]):
    rr = {r["method"]: r for r in summ_primary if (r["protocol"], int(r["unseen"])) == (p, u)}
    draw_panel(ax, rr, f"({tag}) {label}", show_legend=True, legend_ncol=4, legend_fs=7.3)
fig.suptitle("Norman K562 Combinatorial Perturbation Benchmark", fontsize=13, fontweight="bold")
for ext in ["png", "pdf"]:
    fig.savefig(OUT / f"figures/benchmark_norman_4panel_bar_comb_v2.{ext}", dpi=300, bbox_inches="tight")
plt.close(fig)

print("EVAL_PLOT_COMB_V2_DONE", len(records), "condition rows,", len(runs), "method runs", flush=True)
print("WIN_RATES:", json.dumps(win_summary), flush=True)
