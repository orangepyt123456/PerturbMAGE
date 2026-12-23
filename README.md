# PerturbMAGE: Multi-Channel Retrieval of Perturbation Responses with Biological Priors

Official codebase, benchmark splits, aggregated evaluation tables, and figure scripts for:

> **PerturbMAGE: Multi-Channel Retrieval of Perturbation Responses with Biological Priors**  
> Run Chen\* (School of Medicine, Xiamen University) and Haoyang Luo\* (School of Life Sciences, Xiamen University)  
> (\*Equal contribution; Corresponding author: Run Chen, `orangec930@gmail.com`)

---

## Overview

**PerturbMAGE** is a modular, leak-free dual-branch framework (`Full = Agent + Post`) that separates **offline biological prior curation** from **deterministic online perturbation response prediction**:

![PerturbMAGE Framework Architecture](figures/PerturbMAGE_architecture_v3.png)

1. **`Agent` (Non-Parametric Multi-Prior Retrieval)**: Organizes 24 biological prior channels (pathway, PPI, transcription factor, GRN, literature/GenePT, and single-cell foundation model kernels; filtered by cell-context applicability) and learns non-negative simplex weights via nested out-of-fold (OOF) calibration on training perturbations.
2. **`Post` (Parametric Representation Predictor)**: Predicts transcriptional deltas from frozen gene/sequence representations (multi-output Ridge regression for single-gene and noncoding tasks; an additive multi-prior SELU residual MLP `Post-MPN` for combinatorial gene pairs).
3. **`Full` (Leak-Free Fusion)**: Combines `Agent` and `Post` via nested OOF or validation optimization (including ternary simplex gene-grouped OOF shrinkage for unseen combinatorial pairs).

---

## Summary of Main Benchmark Results

### 1. Single-Gene CRISPRi Perturb-seq (K562, RPE1, HepG2; 3 splits × 3 seeds)

Macro-average metrics across K562, RPE1, and HepG2 on DE20 nonself genes (see [`results/single_gene/table1_macro_metrics.csv`](results/single_gene/table1_macro_metrics.csv) and [`table2_background_metrics.csv`](results/single_gene/table2_background_metrics.csv)):

| Model | K562 nMSE ↓ | RPE1 nMSE ↓ | HepG2 nMSE ↓ | Macro nMSE ↓ | MSE ↓ | MAE ↓ | PCC ↑ | Spearman ↑ | Sign ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **PerturbMAGE `Agent-only`** | **0.421** | **0.458** | **0.649** | **0.509** | **0.087** | **0.205** | **0.703** | **0.681** | **0.854** |
| **PerturbMAGE `Full` (`Agent + Post`)** | **0.421** | **0.458** | 0.650 | 0.510 | **0.087** | **0.205** | **0.703** | **0.681** | **0.854** |
| biolord | 0.684 | 0.550 | 0.789 | 0.674 | 0.126 | 0.250 | 0.569 | 0.552 | 0.781 |
| Scouter | 0.674 | 0.629 | 0.866 | 0.723 | 0.120 | 0.238 | 0.533 | 0.511 | 0.771 |
| PerturbMAGE `Post-only` | 0.805 | 0.561 | 0.829 | 0.732 | 0.149 | 0.286 | 0.553 | 0.545 | 0.766 |
| GEARS | 0.745 | 0.596 | 0.900 | 0.747 | 0.134 | 0.266 | 0.517 | 0.509 | 0.747 |

*Multi-channel ablations and negative controls (pathway/PPI removal, graph-identity shuffles, query-label shuffles):* [`results/single_gene/ablation_table_1219.tsv`](results/single_gene/ablation_table_1219.tsv) · [`figures/ablation_table_1219.png`](figures/ablation_table_1219.png) · Biological interpretability case: [`figures/UHRF1_DNMT1_1219.png`](figures/UHRF1_DNMT1_1219.png)

### 2. Combinatorial CRISPRa Perturb-seq (Norman K562; 2 protocols × 3 splits × 3 seeds)

Evaluated on identical common covered test conditions using **Compositional PerturbMAGE** (mean ± SD across 3 splits, 3 seeds/split; see [`results/combinatorial_norman/table_iii.md`](results/combinatorial_norman/table_iii.md)):

| Regime | Method | DE20 nMSE ↓ | DE20 Pearson *r* ↑ | Full-vec *r* ↑ | Top-20 Jaccard ↑ |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Random split** | **Full** | **0.0776 ± 0.0174** | **0.9777 ± 0.0034** | **0.8935 ± 0.0100** | **0.5564 ± 0.0280** |
| | Agent | 0.0837 ± 0.0213 | 0.9755 ± 0.0025 | 0.8852 ± 0.0076 | 0.5478 ± 0.0389 |
| | Post | 0.1266 ± 0.0109 | 0.9612 ± 0.0011 | 0.8693 ± 0.0030 | 0.4793 ± 0.0198 |
| | Scouter | 0.0842 ± 0.0224 | 0.9764 ± 0.0036 | 0.8737 ± 0.0126 | 0.5430 ± 0.0315 |
| | Additive | 0.1497 ± 0.0529 | 0.9667 ± 0.0006 | 0.8659 ± 0.0077 | 0.5042 ± 0.0364 |
| | biolord | 0.2128 ± 0.0104 | 0.9185 ± 0.0078 | 0.7714 ± 0.0058 | 0.3836 ± 0.0191 |
| | GEARS | 0.3451 ± 0.0206 | 0.8452 ± 0.0214 | 0.6988 ± 0.0262 | 0.2973 ± 0.0127 |
| **0 unseen of 2** | **Full** | **0.1048 ± 0.0176** | **0.9704 ± 0.0022** | **0.8676 ± 0.0176** | 0.5501 ± 0.0355 |
| | Agent | 0.1198 ± 0.0068 | 0.9692 ± 0.0038 | 0.8632 ± 0.0179 | **0.5542 ± 0.0183** |
| | Post | 0.1321 ± 0.0203 | 0.9551 ± 0.0015 | 0.8428 ± 0.0216 | 0.4844 ± 0.0060 |
| | Scouter | 0.1093 ± 0.0207 | 0.9703 ± 0.0027 | 0.8435 ± 0.0242 | 0.5292 ± 0.0264 |
| | Additive | 0.1877 ± 0.0553 | 0.9618 ± 0.0039 | 0.8515 ± 0.0233 | 0.5213 ± 0.0524 |
| | biolord | 0.3933 ± 0.0795 | 0.8374 ± 0.0242 | 0.6435 ± 0.0421 | 0.2953 ± 0.0301 |
| | GEARS | 0.4452 ± 0.0253 | 0.7711 ± 0.0649 | 0.6229 ± 0.0366 | 0.2412 ± 0.0157 |
| **1 unseen of 2** | **Full** | **0.3772 ± 0.0886** | **0.8375 ± 0.0591** | **0.7515 ± 0.0425** | **0.3690 ± 0.0355** |
| | Agent | 0.3923 ± 0.0811 | 0.8299 ± 0.0552 | 0.7444 ± 0.0391 | 0.3661 ± 0.0258 |
| | Post | 0.3977 ± 0.1032 | 0.8224 ± 0.0655 | 0.7209 ± 0.0405 | 0.3450 ± 0.0312 |
| | Scouter | 0.4319 ± 0.0900 | 0.8043 ± 0.0710 | 0.6807 ± 0.0447 | 0.3270 ± 0.0214 |
| | Additive | 0.4464 ± 0.0818 | 0.8216 ± 0.0463 | 0.7296 ± 0.0327 | 0.3265 ± 0.0215 |
| | GEARS | 0.4913 ± 0.0643 | 0.7380 ± 0.0418 | 0.6285 ± 0.0360 | 0.2630 ± 0.0179 |
| | biolord | 0.5221 ± 0.1000 | 0.7553 ± 0.0658 | 0.6390 ± 0.0582 | 0.2732 ± 0.0399 |
| **2 unseen of 2** *(7–10 pairs/split)* | **Full** | 0.9423 ± 0.5040 | **0.6361 ± 0.1077** | **0.5646 ± 0.1191** | 0.2838 ± 0.0400 |
| | Agent | 0.8876 ± 0.3086 | 0.6294 ± 0.1131 | 0.5530 ± 0.1243 | 0.2461 ± 0.0512 |
| | Post | 0.9249 ± 0.5442 | 0.6275 ± 0.0956 | 0.5499 ± 0.0985 | **0.2897 ± 0.0405** |
| | biolord | **0.7581 ± 0.1185** | 0.5783 ± 0.1338 | 0.5126 ± 0.1306 | 0.2312 ± 0.0560 |
| | GEARS | 0.8005 ± 0.3322 | 0.6321 ± 0.1169 | 0.5411 ± 0.1303 | 0.2579 ± 0.0378 |
| | Scouter | 0.9013 ± 0.3144 | 0.5517 ± 0.0982 | 0.4759 ± 0.0705 | 0.2293 ± 0.0345 |
| | Additive | 1.1050 ± 0.7686 | 0.6014 ± 0.1070 | 0.5340 ± 0.1467 | 0.2413 ± 0.0649 |

*Reference baselines (`No perturb`: nMSE `1.0000 ± 0.0000`, Pearson `NA`; `Train mean`: `0.6424 / 0.7056 / 0.6909 / 0.8608` nMSE) are included in [`results/combinatorial_norman/table_iii.md`](results/combinatorial_norman/table_iii.md). High nMSE variance in 2 unseen of 2 across all methods is driven by the near-null pair `BCL2L11_BAK1` (truth DE20 mean-squared `0.020`) in split `120703`.*

![Norman K562 Combinatorial Perturbation Benchmark](figures/benchmark_norman_4panel_bar_comb_v2.png)

### 3. Noncoding Cis-Regulatory Extension & Interpretability

- **Within-locus Top-1 ranking** across 6 DC-TAP element–background groups (enhancers, promoters, and CTCF candidates in K562 and WTC11; WTC11 CTCF: `Full` and `Post` tie at `12/24 = 50.0%` vs. nearest-gene `8/24 = 33.3%`): [`figures/main_top1_1216.png`](figures/main_top1_1216.png) · [`results/noncoding/main_top1_1216.tsv`](results/noncoding/main_top1_1216.tsv)
- **Post-hoc Top-20 showcase** across enhancers, promoters, frozen K562 transfer to UCE silencer deletions (`PBX3_Claudia`), and CTCF candidates: [`figures/top20_gene_showcase_1216.png`](figures/top20_gene_showcase_1216.png) · [`results/noncoding/top20_gene_showcase.tsv`](results/noncoding/top20_gene_showcase.tsv)

---

## Repository Structure

```text
PerturbMAGE/
├── code/
│   ├── single_gene/           # Single-gene K562/RPE1/HepG2 benchmark, ablation & negative controls
│   ├── combinatorial/         # Norman K562 Compositional PerturbMAGE & baseline scripts
│   ├── noncoding/             # Enhancer, promoter, CTCF insulator, and UCE silencer scripts
│   └── analysis_figures/      # Ablation tables, UHRF1-DNMT1 / ZBTB17-MYC interpretability, paper figures
├── splits/
│   ├── single_gene/           # Exact train/val/test split JSONs & feature applicability manifests
│   ├── combinatorial_norman/  # Exact random & combination split JSONs (seeds 120701–120703)
│   └── noncoding/             # Exact locus-grouped DC-TAP enhancer, promoter & CTCF split tables
├── results/                   # Aggregated benchmark CSV/TSV tables, ablations, verification JSONs
├── figures/                   # Publication PDF & PNG figures
├── docs/
│   ├── DATA_MANIFEST.md       # Public GEO/Zenodo data accessions & 24-channel prior inventory
│   └── REPRODUCIBILITY.md     # Step-by-step execution instructions
├── requirements.txt
└── LICENSE
```

---

## Environment Setup

```bash
conda create -n perturbmage python=3.10 -y
conda activate perturbmage
pip install -r requirements.txt
```

For external baseline comparisons (`GEARS`, `Scouter`, `biolord`), install each baseline in its native environment following the respective upstream repositories (`gears`, `scouter`, `biolord`).

---

## Quick Out-of-the-Box Verification & Figure Reproduction

Verify all 36 rows of the Norman K562 summary table (`max_diff < 1e-10`) and regenerate publication-size Fig. 3 directly from the public `results/` tables (no raw data or GPU needed):

```bash
pip install -r requirements.txt
python code/analysis_figures/replot_from_results.py
```

## Full Data & Retraining

Large raw single-cell datasets (`*.h5ad`, `hg38.fa`, full prior matrices) are publicly hosted on GEO / Zenodo / ENCODE and are not bundled inside Git to stay within GitHub file limits. See [`docs/DATA_MANIFEST.md`](docs/DATA_MANIFEST.md) for the complete 24-channel prior version & provenance manifest and [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md) for exact retraining commands, reference environment versions, and upstream baseline commits.

---

## License & Contact

This repository is released under the **MIT License** (see [`LICENSE`](LICENSE)).  
For questions or reproduction assistance, please contact Run Chen (`orangec930@gmail.com`) or Haoyang Luo (`yeliang0602@gmail.com`).
