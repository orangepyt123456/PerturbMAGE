# Reproducibility Guide

This guide clearly separates **(A) Out-of-the-box verification & figure reproduction** (runs directly on the public files inside this repository in seconds) from **(B) Full end-to-end model retraining** (requires downloading large public Perturb-seq/prior datasets listed in [`docs/DATA_MANIFEST.md`](DATA_MANIFEST.md) and setting local data roots).

---

## Reference Computing Environment

Primary GPU experiments (Norman K562 Compositional PerturbMAGE and deep baselines) were run on:
- **OS / Hardware**: Linux `4.18.0-372.9.1.el8.x86_64`, 2 × NVIDIA A30 (24 GB)
- **Python / CUDA stack**: Python `3.10.19`, PyTorch `2.9.1+cu128` (CUDA `12.8`), NumPy `2.2.6`, SciPy `1.15.3`, pandas `2.3.3`, scikit-learn `1.7.2`, matplotlib `3.10.8`, h5py `3.15.1`, anndata `0.11.4`
- **External baseline upstream commits**:
  - `GEARS`: `https://github.com/snap-stanford/GEARS.git` @ `f374e43`
  - `Scouter`: `https://github.com/PancakeZoy/scouter.git` @ `fe2a73b`
  - `biolord`: `https://github.com/nitzanlab/biolord.git` @ `b768879`

---

## (A) Out-of-the-Box Verification & Figure Reproduction (Runs Immediately)

No external raw data or GPU is required to verify the published Norman K562 summary statistics and regenerate publication-grade figures directly from `results/`:

```bash
pip install -r requirements.txt
python code/analysis_figures/replot_from_results.py
```

This script:
1. Recomputes all 36 rows (10 numeric columns) of `results/combinatorial_norman/summary.tsv` from `results/combinatorial_norman/common_run_metrics.tsv` and asserts `max_diff < 1e-10`;
2. Regenerates the publication-sized (7.16 in IEEE double-column, shared top legend) Fig. 3 at `figures/benchmark_norman_4panel_bar_comb_v2.{pdf,png}`;
3. Regenerates the single-gene summary verification plot from `results/single_gene/table2_background_metrics.csv`.

---

## (B) End-to-End Retraining Workflows

> **Important note on frozen intermediate artifacts & paths**: The research scripts under `code/` preserve the exact cluster paths (`R`, `S`, `B`) used during benchmark execution so all provenance remains auditable. Before retraining on a new machine, update the root path constants at the top of each script. Several preparation scripts (`prepare_1207.py`, `build_splits.py`) read frozen intermediate condition/kernel/feature caches (`truth_all.npz`, `Full_X.npy`, `ready.json`, `priors.npz`) constructed from the raw GEO/Zenodo/prior files in [`docs/DATA_MANIFEST.md`](DATA_MANIFEST.md) via `build_gene_eval_v1.py`, `extract_fm_gene_embeddings_v1.py`, and `gene_prior_graph.py`. Large binary caches (>100 MB) are excluded from Git and can be rebuilt from the raw public sources or requested from the corresponding author.
>
> **Archived scripts**: `code/single_gene/train_gene_post_v1.py` and `train_gene_post_v1_1.py` (which require `pyarrow`) are historical v1 development scripts retained for provenance and are not part of the formal 1207 / combinatorial benchmark entrypoints.

### 1. Single-Gene Benchmark (K562, RPE1, HepG2; 3 backgrounds × 3 splits × 3 seeds = 27 runs)

All required helper modules (`run_eperturb_paper_v14.py`, `paper_common_v14.py`, `gene_system_v12.py`, `train_system_v12.py`, `run_gears_v13.py`, `native_common_v13.py`, `native_exact_speed_v13.py`, `gears_setup_exact_v13.py`, `gears_indices_exact_v14.py`, `masked_ridge_v1.py`) are included under `code/single_gene/`.

```bash
# 1. Prepare aligned datasets & splits (splits/single_gene/{k562,rpe1,hepg2}/)
python code/single_gene/prepare_1207.py

# 2. Train & evaluate PerturbMAGE (Agent-only, Post-only, Full) across all 27 runs
for bg in k562 rpe1 hepg2; do
  for split in 120701 120702 120703; do
    for seed in 1 2 3; do
      python code/single_gene/run_own_1207.py "$bg" "$split" "$seed"
    done
  done
done

# 3. Run multi-channel family ablations & negative controls
for bg in k562 rpe1 hepg2; do
  for split in 120701 120702 120703; do
    for seed in 1 2 3; do
      python code/single_gene/run_ablation_1207.py "$bg" "$split" "$seed"
    done
  done
done

# 4. External baselines (run in their respective native environments)
#    python code/single_gene/run_gears_1207.py <bg> <split> <seed>
#    python code/single_gene/run_scouter_1207.py <bg> <split> <seed>
#    python code/single_gene/run_biolord_1207.py <bg> <split> <seed>

# 5. Aggregate common-target metrics & paired bootstrap intervals
python code/single_gene/score_report_1207.py
```

### 2. Combinatorial Benchmark (Norman K562 — Compositional PerturbMAGE; 18 runs)

```bash
# 1. Aggregate condition means & native single-cell matrices (for GEARS/Scouter)
python code/combinatorial/prepare_data.py
python code/combinatorial/prepare_native.py   # builds native_cells.npz & cell_condition_codes.npy
python code/combinatorial/build_splits.py     # builds splits/combinatorial_norman/ & priors.npz

# 2. Run all 18 Compositional PerturbMAGE jobs (2 protocols x 3 splits x 3 seeds; ~3-4 min on A30)
python code/combinatorial/train_comb_v2.py --protocol random --splits 120701,120702,120703 --seeds 1,2,3 --device cuda:0
python code/combinatorial/train_comb_v2.py --protocol combination --splits 120701,120702,120703 --seeds 1,2,3 --device cuda:0

# 3. Run legacy own baseline & external baselines on identical splits
#    for p in random combination; do for s in 120701 120702 120703; do for r in 1 2 3; do
#      python code/combinatorial/train_own.py "$p" "$s" "$r"
#      python code/combinatorial/train_gears.py "$p" "$s" "$r"
#      python code/combinatorial/train_scouter.py "$p" "$s" "$r"
#      python code/combinatorial/train_biolord.py "$p" "$s" "$r"
#    done; done; done

# 4. Full prediction-level evaluation on common covered test conditions + Fig. 3 generation
python code/combinatorial/evaluate_plot_comb_v2.py
```

### 3. Noncoding Cis-Regulatory Extension & Interpretability Figures

- Exact locus-grouped noncoding splits are published in `splits/noncoding/` (`enhancer_*`, `promoter_splits.tsv.gz`, `insulator_ctcf_splits.tsv.gz`).
- Training & ranking scripts are in `code/noncoding/` (`prepare_three_elements.py`, `run_three_routes_formal_v1.py`, `run_repeated_routes.py`, `promoter_three_routes.py`, `insulator_train.py`, `sil_recovery.py`).
- Publication figure & interpretability scripts are in `code/analysis_figures/` (`replot_from_results.py`, `build_ablation_1219.py`, `figure_1219.py`, `build_1216.py`, `plot_architecture_v3.py`, `draw_algorithms.py`).
