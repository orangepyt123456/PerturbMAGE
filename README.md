# PerturbMAGE: Multi-Channel Retrieval of Perturbation Responses with Biological Priors

Official codebase, benchmark splits, aggregated evaluation tables, and figure scripts for:

> **PerturbMAGE: Multi-Channel Retrieval of Perturbation Responses with Biological Priors**  
> Run Chen\* (School of Medicine, Xiamen University) and Haoyang Luo\* (School of Life Sciences, Xiamen University)  
> (\*Equal contribution; Corresponding author: Run Chen, `orangec930@gmail.com`)

---

## Overview

**PerturbMAGE** is a modular, leak-free dual-branch framework (`Full = Agent + Post`) that separates **offline biological prior curation** from **deterministic online perturbation response prediction**:

1. **`Agent` (Non-Parametric Multi-Prior Retrieval)**: Organizes 24 biological prior channels (pathway, PPI, transcription factor, GRN, literature/GenePT, and single-cell foundation model kernels; filtered by cell-context applicability) and learns non-negative simplex weights via nested out-of-fold (OOF) calibration on training perturbations.
2. **`Post` (Parametric Representation Predictor)**: Predicts transcriptional deltas from frozen gene/sequence representations (multi-output Ridge regression for single-gene and noncoding tasks; an additive multi-prior SELU residual MLP `Post-MPN` for combinatorial gene pairs).
3. **`Full` (Leak-Free Fusion)**: Combines `Agent` and `Post` via nested OOF or validation optimization (including ternary simplex gene-grouped OOF shrinkage for unseen combinatorial pairs).

### Summary of Main Benchmark Results

- **Single-gene CRISPRi Perturb-seq (K562, RPE1, HepG2; 3 splits × 3 seeds, DE20 nonself nMSE ↓)**:
  - PerturbMAGE `Agent-only`: **0.509** (`0.421 / 0.458 / 0.649`)
  - PerturbMAGE `Full`: **0.510** (`0.421 / 0.458 / 0.650`)
  - Baselines: `biolord` `0.675` (−24.5% error reduction), `Scouter` `0.723` (−29.6%), `Post-only` `0.732`, `GEARS` `0.747` (−31.8%).
- **Combinatorial CRISPRa Perturb-seq (Norman K562; 2 protocols × 3 splits × 3 seeds, common covered conditions)**:
  - **Random split**: `Full` **0.0776 nMSE / 0.9777 DE20 r** (#1; beats Scouter `0.0842 / 0.9764` on 3/3 splits)
  - **0 unseen of 2**: `Full` **0.1048 nMSE / 0.9704 DE20 r** (#1; beats Scouter `0.1093 / 0.9703`)
  - **1 unseen of 2**: `Full` **0.3772 nMSE / 0.8375 DE20 r** (#1; −12.7% nMSE vs. Scouter `0.4319 / 0.8043`, 3/3 splits)
  - **2 unseen of 2** (7–10 pairs/split): `Full` **0.6361 DE20 r / 0.5646 full-vec r** (#1 correlation; high nMSE variance across all methods driven by near-null pair `BCL2L11_BAK1`).
- **Noncoding Cis-Regulatory Extension (DC-TAP K562/WTC11 enhancers, promoters, CTCF candidates + frozen K562 transfer to UCE silencer deletions)**:
  - Within-locus Top-1 ranking across 6 element–background groups (WTC11 CTCF: `Full` and `Post` tie at `12/24 = 50.0%` vs. nearest-gene `8/24 = 33.3%`) and 4 post-hoc Top-20 gene-level showcase loci.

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
│   └── combinatorial_norman/  # Exact random & combination split JSONs (seeds 120701–120703)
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

## Data & Reproduction

Large raw single-cell datasets (`*.h5ad`, `hg38.fa`, full prior matrices) are publicly hosted on GEO / Zenodo / ENCODE and are not bundled inside Git to stay within GitHub file limits. See [`docs/DATA_MANIFEST.md`](docs/DATA_MANIFEST.md) for all accession numbers and [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md) for exact commands to reproduce single-gene, combinatorial, and noncoding benchmarks.

---

## License & Contact

This repository is released under the **MIT License** (see [`LICENSE`](LICENSE)).  
For questions or reproduction assistance, please contact Run Chen (`orangec930@gmail.com`) or Haoyang Luo (`yeliang0602@gmail.com`).
