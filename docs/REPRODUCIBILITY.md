# Reproducibility Guide

> Note: Scripts in `code/` preserve the exact paths used during benchmark execution; before re-running on a new machine, update the data root constants (`R`, `S`) at the top of each script to point to your local download directory.

## 1. Single-Gene Benchmark (K562, RPE1, HepG2)
1. Download the Replogle K562 essential, RPE1, and `GSE264667` HepG2 datasets and prior tables listed in `docs/DATA_MANIFEST.md`.
2. Prepare aligned datasets and splits (`splits/single_gene/`): `code/single_gene/prepare_1207.py`
3. Train & evaluate PerturbMAGE (`Agent-only`, `Post-only`, `Full`): `code/single_gene/run_own_1207.py`
4. Run multi-channel family ablations and negative controls: `code/single_gene/run_ablation_1207.py`
5. Train external baselines on identical splits: `run_gears_1207.py`, `run_scouter_1207.py`, `run_biolord_1207.py`
6. Aggregate common-target metrics & paired bootstrap intervals: `code/single_gene/score_report_1207.py`

## 2. Combinatorial Benchmark (Norman K562 — Compositional PerturbMAGE)
1. Aggregate Norman K562 condition means and build splits (`splits/combinatorial_norman/`):
   - `python code/combinatorial/prepare_data.py`
   - `python code/combinatorial/build_splits.py`
2. Run all 18 Compositional PerturbMAGE runs (`2 protocols × 3 splits × 3 seeds`, GPU recommended, ~3–4 min on A30):
   - `python code/combinatorial/train_comb_v2.py --protocol random --splits 120701,120702,120703 --seeds 1,2,3 --device cuda:0`
   - `python code/combinatorial/train_comb_v2.py --protocol combination --splits 120701,120702,120703 --seeds 1,2,3 --device cuda:0`
3. Run external baselines (`train_gears.py`, `train_scouter.py`, `train_biolord.py`) and legacy `train_own.py` on identical splits.
4. Compute Table S1 on identical common covered test conditions and generate Fig. 3 (8-bar 4-panel PDF + 300 dpi PNG):
   - `python code/combinatorial/evaluate_plot_comb_v2.py`

## 3. Noncoding Cis-Regulatory Extension & Interpretability Figures
- Enhancer, promoter, CTCF insulator, and UCE silencer scripts are under `code/noncoding/` (`prepare_three_elements.py`, `run_three_routes_formal_v1.py`, `promoter_three_routes.py`, `insulator_train.py`, `sil_recovery.py`).
- Publication figure & ablation table scripts are under `code/analysis_figures/` (`build_ablation_1219.py`, `figure_1219.py`, `build_1216.py`, `plot_architecture_v3.py`, `draw_algorithms.py`).
