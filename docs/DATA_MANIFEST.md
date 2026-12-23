# Data & 24-Channel Biological Prior Version Manifest

All perturbation datasets and biological prior resources used in PerturbMAGE are derived from publicly available repositories (GEO, Zenodo, ENCODE, STRING, Reactome, GO, MSigDB, OmniPath, ChIP-Atlas, and HuggingFace).

---

## 1. Perturbation Datasets & Reference Genome

| Task | Dataset | Cell Context(s) | Accession / Official Source |
| :--- | :--- | :--- | :--- |
| Single-gene CRISPRi | Replogle et al. (2022) Essential | K562, RPE1 | scPerturb Zenodo (`10.5281/zenodo.13350497`) / Cell 2022 |
| Single-gene CRISPRi | Replogle / Nadig et al. (2024) | HepG2 | GEO `GSE264667` / Arc Institute mirror (`arcinstitute/Replogle-Nadig-Preprint`) |
| Combinatorial CRISPRa | Norman et al. (2019) | K562 | GEO `GSE133344` / scPerturb Zenodo (`10.5281/zenodo.13350497`) |
| Noncoding CRISPRi | Ray et al. (2025) DC-TAP-seq | K562, WTC11 | GEO `GSE303901` / `https://github.com/EngreitzLab/DC_TAP_Paper` |
| Noncoding external (enhancer) | Gasperini et al. (2019) | K562 | GEO `GSE120861` |
| Noncoding silencer transfer | Li et al. (2024) UCE deletions | K562 | GEO `GSE247234` (bulk), `GSE254241` (scRNA) |
| Reference genome & annotation | GRCh38 / GENCODE v29 | Human | GENCODE Release 29 (`gencode.v29.basic.annotation.gtf.gz`) |

---

## 2. Complete 24-Channel Biological Prior Version & Provenance Manifest

- **Gene universe**: `24,781` human genes aligned via HGNC / Ensembl IDs (`code/single_gene/build_gene_eval_v1.py`).
- **Context masking**: `14` human-general channels are active in all cell contexts (`K562`, `RPE1`, `HepG2`, `Norman K562`); `10` K562-derived channels (`tf_chip_k562`, `grn_*`, `fm_*_hidden`, `fm_*_attention`) are enabled **only** in K562 contexts and masked out in RPE1 and HepG2 (see exact per-context masks in `splits/single_gene/{k562,rpe1,hepg2}/feature_source.json`).
- **Compositional `Agent-Comb` (Norman K562)**: uses the 24 Norman kernels plus direct GenePT cosine similarity (`25` retrieval channels total; `Post-MPN` uses GenePT 1,536-d + 64-d SVD of the 24 single-gene prior kernels).
- **Control-only construction for data-derived K562 channels**: All K562 expression-derived channels (GRN and FM hidden/attention) were constructed strictly from **unperturbed K562 control cells** (`holdout_used: false`); no perturbed test-target responses were used to build prior channels.

| # | Channel Name | Family | Context Scope | Raw Source File / Checkpoint | Source / Release Version & Provenance | Construction Rule & Edge Count (Universe = 24,781) | Build Script & Timestamp (UTC) |
| :-: | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | `pathway_go` | Pathway | General | `goa_human.gaf.gz` (15 MB) | Gene Ontology human GAF (GO Biological Process) | Capped Jaccard top-32 neighbors (max set size 400); 11,026 terms, 466,339 top-k edges | `build_gene_eval_v1.py` (2026-11-30) |
| 2 | `pathway_kegg` | Pathway | General | `KEGG_2021_Human.txt` (205 KB) | Enrichr `KEGG_2021_Human` gene-set library | Capped Jaccard top-32 (max set size 400); 320 sets, 230,865 top-k edges | `build_gene_eval_v1.py` (2026-11-30) |
| 3 | `pathway_reactome` | Pathway | General | `Ensembl2Reactome_All_Levels.txt` (503 MB) | Reactome Ensembl mapping (All Levels) | Capped Jaccard top-32 (max set size 400); 2,839 pathways, 341,539 top-k edges | `build_gene_eval_v1.py` (2026-11-30) |
| 4 | `pathway_hallmark` | Pathway | General | `MSigDB_Hallmark_2020.txt` (44 KB) | MSigDB Hallmark 2020 (50 gene sets) | Capped Jaccard top-32 (max set size 400); 50 sets, 139,217 top-k edges | `build_gene_eval_v1.py` (2026-11-30) |
| 5 | `ppi_string` | PPI | General | `9606.protein.links.detailed.v12.0.txt.gz` (134 MB), `9606.protein.info.v12.0.txt.gz` | STRING v12.0 (*Homo sapiens*, taxid 9606) | Undirected links with `experimental >= 400` or `database >= 400`; 18,495 genes, 318,966 edges | `build_gene_eval_v1.py` (2026-11-30) |
| 6 | `lit_genept` | Literature | General | `GenePT_emebdding_v2.zip` (548 MB) → `GenePT_gene_embedding_ada_text.pickle` (440 MB) | GenePT v2 OpenAI `text-embedding-ada-002` (Zenodo `10833191`; Chen & Zou, *Nat. Biomed. Eng.* 2025) | Cosine top-32 neighbors (1,536-d); 20,438 mapped genes, 654,016 edges (+ direct cosine channel in Norman `Agent-Comb`) | `build_gene_eval_v1.py` (2026-11-30) |
| 7 | `lit_extri` | Literature | General | `collectri.tsv` (17 MB) | ExTRI text-mined subset via OmniPath CollecTRI (`sources` containing `ExTRI`) | Directed TF–target edges (`sign ∈ {-1,0,+1}`); 39,346 edges | `build_gene_eval_v1.py` (2026-11-30) |
| 8 | `tf_collectri` | TF | General | `collectri.tsv` (17 MB) | OmniPath CollecTRI regulons | Directed TF–target edges; 44,778 edges | `build_gene_eval_v1.py` (2026-11-30) |
| 9 | `tf_dorothea` | TF | General | `dorothea_AB.tsv` (5.2 MB) | OmniPath DoRothEA confidence levels A & B | Directed TF–target edges (levels A/B only); 14,995 edges | `build_gene_eval_v1.py` (2026-11-30) |
| 10 | `tf_trrust` | TF | General | `trrust_rawdata.human.tsv` (291 KB) | TRRUST v2 human curated transcriptional regulatory interactions (2018-04-16 release) | Directed TF–target edges; 8,250 edges | `build_gene_eval_v1.py` (2026-11-30) |
| 11 | `tf_signor` | TF | General | `signor_transcriptional.tsv` (810 KB) | OmniPath `resources=SIGNOR&types=transcriptional` (separated from CollecTRI for ablation) | Directed transcriptional edges with `SIGNOR` source; 957 edges | `build_gene_eval_v1.py` (2026-11-30) |
| 12 | `tf_chip_k562` | TF | **K562-only** | `chipatlas_k562_tf_antigens.json` + `chipatlas_hg38_target5_cache/` (779 TF TSVs) | ChIP-Atlas GRCh38 TSS ±5 kb target genes (K-562 cell track) | Max MACS2 score ≥ 800 in K-562, top-100 targets per TF; 29,549 edges | `build_gene_eval_v1.py` (2026-11-30) |
| 13 | `fm_scgpt` | FM (token) | General | `tdc/scGPT` (`default_gene_vocab.json`, 48,292 vocab) | scGPT human pretrained token embeddings (`https://huggingface.co/tdc/scGPT`) | Static LayerNorm token embeddings (512-d), cosine top-32; 21,634 genes, 692,288 edges | `extract_fm_gene_embeddings_v1.py` (2026-12-01) |
| 14 | `fm_geneformer` | FM (token) | General | `ctheodoris/Geneformer` (`Geneformer-V1-10M`, `gene_dictionaries_30m`) | Geneformer V1-10M pretrained token embeddings (`https://huggingface.co/ctheodoris/Geneformer`) | Static token embeddings (256-d), cosine top-32; 18,875 genes, 604,000 edges | `extract_fm_gene_embeddings_v1.py` (2026-12-01) |
| 15 | `fm_scfoundation` | FM (token) | General | `perturblab/scfoundation-gene` (`OS_scRNA_gene_index.19264.tsv`) | scFoundation gene pretrained static positional embeddings (`https://huggingface.co/perturblab/scfoundation-gene`) | Static gene table (768-d), cosine top-32; 18,205 genes, 582,560 edges | `extract_fm_gene_embeddings_v1.py` (2026-12-01) |
| 16–17 | `fm_scgpt_hidden`, `fm_scgpt_attention` | FM (context) | **K562-only** | `tdc/scGPT` + 128 K562 control cells (`ReplogleWeissman2022_K562_essential.h5ad`) | Contextual hidden states (512-d) & attention weights on 128 unperturbed K562 control cells | 8,256 expressed genes; zero perturbed/test cells used | `fm_context_v1_1/scgpt` (2026-12-02) |
| 18–19 | `fm_geneformer_hidden`, `fm_geneformer_attention` | FM (context) | **K562-only** | `Geneformer-V1-10M` + same 128 K562 control cells | Contextual hidden states (256-d) & attention weights on 128 unperturbed K562 control cells | 7,812 expressed genes; zero perturbed/test cells used | `extract_geneformer_context_v1_1.py` (2026-12-02) |
| 20–21 | `fm_scfoundation_hidden`, `fm_scfoundation_attention` | FM (context) | **K562-only** | `scfoundation-gene` + same 128 K562 control cells | Contextual hidden states (768-d) & attention weights on 128 unperturbed K562 control cells | 8,047 expressed genes; zero perturbed/test cells used | `fm_context_v1_1/scfoundation` (2026-12-02) |
| 22 | `grn_ppcor` | GRN | **K562-only** | K562 training control scRNA pool (5,000 control cells, seed `20261130`, Adamson excluded) | Ridge-regularized partial correlation (`ridge_frac=0.05`) on top-3,000 `mean_log1p` genes | Top-32 by \|partial corr\| per gene; 55,367 edges; unperturbed controls only | `channel3_v1_2` (2026-12-02) |
| 23 | `grn_grnboost2` | GRN | **K562-only** | Same explicit K562 training controls only (`holdout_used: false`) | GRNBoost2 / Arboreto on K562 control cells | Directed TF–target regulatory edges; unperturbed controls only | `channel3_v1_2` (2026-12-03) |
| 24 | `grn_scenic` | GRN | **K562-only** | Same explicit K562 controls + cisTarget v10 feather DBs (`hg38_10kbp` SHA1 `60fe4462...`, `hg38_500bp` SHA1 `d9d4e927...`, `motifs-v10nr_clust`) | pySCENIC motif-pruned regulons (`holdout_used: false`) | 180 regulons, 17,507 edges; unperturbed controls only | `channel3_v1_2` (2026-12-03) |

---

## 3. Noncoding Split & Feature Provenance

- **Published split tables (`splits/noncoding/`)**:
  - `enhancer_splits_reference.tsv.gz` and `enhancer_splits_20261213..20261217.tsv.gz` (DC-TAP K562 & WTC11 locus-grouped splits; zero locus group crosses train/val/test)
  - `enhancer_extended_splits.tsv.gz` (extended candidate coverage locus-grouped splits)
  - `promoter_splits.tsv.gz` and `insulator_ctcf_splits.tsv.gz` (DC-TAP promoter & CTCF candidate locus-grouped splits)
- **Noncoding features**: TSS distance transforms, five ENCODE/DC-TAP chromatin tracks (H3K27ac, H3K4me1, H3K4me3, DNase/DHS, CTCF; with explicit missingness indicators where applicable in `insulator_train.py`), 512 bp GRCh38 DNA 3-mer frequencies, and frozen scGPT token gene embeddings (`fm_scgpt_token_v1.npz`).
