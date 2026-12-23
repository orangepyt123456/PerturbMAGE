#!/usr/bin/env python3
"""
Standalone, out-of-the-box figure & summary verification script for PerturbMAGE.
Reads ONLY public aggregated tables inside `results/` (no raw datasets or server paths required):
  1. Verifies Norman K562 `summary.tsv` from `common_run_metrics.tsv` (max abs diff < 1e-10).
  2. Generates publication-size (IEEE double-column 7.16 in, >=7.5 pt text, shared top legend)
     Fig. 3: `figures/benchmark_norman_4panel_bar_comb_v2.{pdf,png}`.
  3. Generates single-gene summary verification plot from `results/single_gene/table2_background_metrics.csv`.
"""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np


def verify_norman_summary(results_dir: Path):
    runs_path = results_dir / "combinatorial_norman/common_run_metrics.tsv"
    summ_path = results_dir / "combinatorial_norman/summary.tsv"
    runs = list(csv.DictReader(runs_path.open(encoding="utf-8"), delimiter="\t"))
    summ = list(csv.DictReader(summ_path.open(encoding="utf-8"), delimiter="\t"))

    grouped = defaultdict(list)
    for r in runs:
        grouped[(r["protocol"], int(r["unseen"]), r["method"], r["split"])].append(r)

    max_diff = 0.0
    checked = 0
    for row in summ:
        p, u, m = row["protocol"], int(row["unseen"]), row["method"]
        splits = sorted({k[3] for k in grouped if k[:3] == (p, u, m)})
        for metric in ["nMSE", "MSE", "pearson", "de20_pearson", "jaccard"]:
            vals = []
            for s in splits:
                s_vals = [float(x[metric]) for x in grouped[(p, u, m, s)] if np.isfinite(float(x[metric]))]
                vals.append(float(np.mean(s_vals)) if s_vals else float("nan"))
            mean_v = float(np.nanmean(vals)) if np.isfinite(vals).any() else float("nan")
            sd_v = float(np.nanstd(vals, ddof=1)) if len(vals) > 1 and np.isfinite(vals).all() else float("nan")
            ref_m, ref_s = float(row[metric]), float(row[metric + "_sd"])
            if np.isfinite(ref_m):
                max_diff = max(max_diff, abs(mean_v - ref_m))
                checked += 1
            if np.isfinite(ref_s):
                max_diff = max(max_diff, abs(sd_v - ref_s))
                checked += 1
    assert max_diff < 1e-10, f"Summary verification mismatch: max_diff={max_diff}"
    print(f"[OK] Verified {len(summ)} rows ({checked} numeric entries) of Norman summary.tsv (max_diff={max_diff:.2e})")
    return summ


def plot_norman_fig3_print(summ, out_dir: Path):
    """
    Publication-grade 2x2 Norman K562 benchmark figure sized directly for IEEE double-column
    (7.16 in wide) with a single shared top legend so all text renders at >= 7.5 pt in print.
    """
    plot_order = [
        "Train_mean", "Additive",
        "Agent_Comb", "Post_MPN", "Full_Comb_v2",
        "GEARS", "Scouter", "biolord",
    ]
    display = {
        "Train_mean": "Train mean",
        "Additive": "Additive",
        "Agent_Comb": "Agent",
        "Post_MPN": "Post",
        "Full_Comb_v2": "Full",
        "GEARS": "GEARS",
        "Scouter": "Scouter",
        "biolord": "biolord",
    }
    colors = {
        "Train_mean": "#c5ccd4",
        "Additive": "#6f747b",
        "Agent_Comb": "#3276a8",
        "Post_MPN": "#df9346",
        "Full_Comb_v2": "#1a857b",
        "GEARS": "#9a68b0",
        "Scouter": "#cf668e",
        "biolord": "#6d84bd",
    }
    specs = [
        ("random", 0, "(a) Random split"),
        ("combination", 0, "(b) 0 unseen of 2"),
        ("combination", 1, "(c) 1 unseen of 2"),
        ("combination", 2, "(d) 2 unseen of 2"),
    ]
    metrics_plot = [
        ("nMSE", "DE20 nonself nMSE"),
        ("de20_pearson", "DE20 nonself Pearson r"),
    ]

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#222222",
        "axes.linewidth": 0.75,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "savefig.facecolor": "white",
    })

    # Native IEEE two-column width (7.16 in) -> zero downscaling shrink in LaTeX!
    fig, axes = plt.subplots(2, 2, figsize=(7.16, 4.80))
    fig.subplots_adjust(left=0.075, right=0.99, bottom=0.070, top=0.765, wspace=0.15, hspace=0.34)

    n_m = len(plot_order)
    bar_w = 0.098
    centers = np.array([0.0, 1.12])
    offsets = (np.arange(n_m) - (n_m - 1) / 2.0) * bar_w

    for idx, (ax, (p, u, title)) in enumerate(zip(axes.flat, specs)):
        rr = {r["method"]: r for r in summ if (r["protocol"], int(r["unseen"])) == (p, u)}
        max_top = 1.0
        for c_idx, (mk, _) in enumerate(metrics_plot):
            cx = centers[c_idx]
            for j, m in enumerate(plot_order):
                val = float(rr[m][mk])
                sd = float(rr[m][mk + "_sd"])
                x = cx + offsets[j]
                if np.isfinite(val):
                    yerr = sd if np.isfinite(sd) else 0.0
                    ax.bar(
                        x, val, width=bar_w,
                        color=colors[m],
                        edgecolor="#1a1a1a", linewidth=0.55,
                        zorder=3,
                    )
                    if yerr > 0:
                        ax.errorbar(
                            x, val, yerr=yerr,
                            fmt="none", ecolor="#1a1a1a",
                            elinewidth=0.68, capsize=1.6, capthick=0.68,
                            zorder=4,
                        )
                    max_top = max(max_top, val + yerr)

        ax.axhline(1.0, color="#777777", linestyle="--", linewidth=0.75, zorder=1)
        ax.grid(axis="y", color="#e0e0e0", linestyle="-", linewidth=0.5, alpha=0.85, zorder=0)
        ax.set_axisbelow(True)

        ax.set_xticks(centers)
        ax.set_xticklabels([lbl for _, lbl in metrics_plot], fontsize=7.8)
        if idx % 2 == 0:
            ax.set_ylabel("Score", fontsize=8.0)
        ax.set_title(title, fontsize=8.8, fontweight="bold", pad=4)

        y_upper = 2.02 if (p == "combination" and u == 2) else 1.18
        ax.set_ylim(0, y_upper)
        ax.set_xlim(centers[0] - (n_m / 2.0 + 0.65) * bar_w, centers[1] + (n_m / 2.0 + 0.65) * bar_w)
        ax.tick_params(axis="y", labelsize=7.5, length=3.0, width=0.7)
        ax.tick_params(axis="x", length=3.0, width=0.7)

        # Clean non-overlapping label for dashed y=1.0 line (above right cluster on (d), center gap on (a)-(c))
        if p == "combination" and u == 2:
            ax.text(
                1.12, 1.0 + 0.03 * y_upper,
                "No perturb (nMSE = 1.0)",
                ha="center", va="bottom", fontsize=6.8, color="#555555",
                bbox=dict(facecolor="white", edgecolor="none", pad=0.6, alpha=0.9),
                zorder=5,
            )
        else:
            ax.text(
                0.56, 1.0 + 0.025 * y_upper,
                "No perturb (nMSE = 1.0)",
                ha="center", va="bottom", fontsize=6.8, color="#555555",
                bbox=dict(facecolor="white", edgecolor="none", pad=0.6, alpha=0.9),
                zorder=5,
            )

    handles = [
        Patch(facecolor=colors[m], edgecolor="#1a1a1a", linewidth=0.55, label=display[m])
        for m in plot_order
    ]
    fig.suptitle("Norman K562 Combinatorial Perturbation Benchmark", fontsize=9.8, fontweight="bold", y=0.975)
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.53, 0.925),
        ncol=4,
        frameon=True,
        facecolor="white",
        edgecolor="#cccccc",
        fontsize=7.6,
        handlelength=1.15,
        handleheight=0.8,
        columnspacing=1.1,
        handletextpad=0.45,
        borderpad=0.35,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ["pdf", "png"]:
        out_path = out_dir / f"benchmark_norman_4panel_bar_comb_v2.{ext}"
        fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Saved print-size Fig. 3 to {out_dir / 'benchmark_norman_4panel_bar_comb_v2.pdf'} (.png)")


def plot_single_gene_summary(results_dir: Path, out_dir: Path):
    rows = list(csv.DictReader((results_dir / "single_gene/table2_background_metrics.csv").open(encoding="utf-8")))
    models = ["Agent-only", "Full", "biolord", "Scouter", "Post-only", "GEARS"]
    bgs = [("k562", "K562"), ("rpe1", "RPE1"), ("hepg2", "HepG2")]
    colors = ["#3276a8", "#1a857b", "#6d84bd", "#cf668e", "#df9346", "#9a68b0"]

    lookup = {(r["dataset"], r["model"]): float(r["nMSE"]) for r in rows}
    fig, ax = plt.subplots(figsize=(6.8, 3.2), layout="constrained")
    x = np.arange(len(bgs))
    w = 0.125
    for i, (m, col) in enumerate(zip(models, colors)):
        vals = [lookup[(bg, m)] for bg, _ in bgs]
        ax.bar(x + (i - (len(models) - 1) / 2) * w, vals, width=w, color=col, edgecolor="#1a1a1a", linewidth=0.55, label=m, zorder=3)
    ax.axhline(1.0, color="#777777", linestyle="--", linewidth=0.75, zorder=1)
    ax.grid(axis="y", color="#e0e0e0", linewidth=0.5, zorder=0)
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in bgs], fontsize=8.5)
    ax.set_ylabel("DE20 nonself nMSE (lower is better)", fontsize=8.5)
    ax.set_title("Single-Gene CRISPRi Benchmark (Replogle K562, RPE1; Nadig HepG2)", fontsize=9.2, fontweight="bold")
    ax.set_ylim(0, 1.08)
    ax.legend(ncol=3, fontsize=7.5, frameon=True, facecolor="white", edgecolor="#cccccc", loc="upper left")
    for ext in ["pdf", "png"]:
        fig.savefig(out_dir / f"single_gene_benchmark_summary.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Saved single-gene verification figure to {out_dir / 'single_gene_benchmark_summary.pdf'} (.png)")


def main():
    root = Path(__file__).resolve().parents[2]
    ap = argparse.ArgumentParser(description="Replot PerturbMAGE benchmark figures directly from public results/.")
    ap.add_argument("--results-dir", type=Path, default=root / "results")
    ap.add_argument("--out-dir", type=Path, default=root / "figures")
    args = ap.parse_args()

    summ = verify_norman_summary(args.results_dir)
    plot_norman_fig3_print(summ, args.out_dir)
    plot_single_gene_summary(args.results_dir, args.out_dir)


if __name__ == "__main__":
    main()
