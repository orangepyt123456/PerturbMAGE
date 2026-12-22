# Data & Biological Prior Manifest

All datasets analyzed in PerturbMAGE are publicly available from GEO, Zenodo (scPerturb), ENCODE, and public biological knowledgebases.

## 1. Perturbation Datasets

| Task | Dataset | Cell Context(s) | Accession / Source |
| --- | --- | --- | --- |
| Single-gene CRISPRi | Replogle et al. (2022) Essential | K562, RPE1 | scPerturb Zenodo (`13350497`) / Cell 2022 |
| Single-gene CRISPRi | Replogle / Nadig et al. (2024) | HepG2 | GEO `GSE264667` / Arc Institute mirror |
| Combinatorial CRISPRa | Norman et al. (2019) | K562 | GEO `GSE133344` / scPerturb Zenodo (`13350497`) |
| Noncoding CRISPRi | Ray et al. (2025) DC-TAP-seq | K562, WTC11 | GEO `GSE303901` / `EngreitzLab/DC_TAP_Paper` |
| Noncoding external (enhancer) | Gasperini et al. (2019) | K562 | GEO `GSE120861` |
| Noncoding silencer transfer | Li et al. (2024) UCE deletions | K562 | GEO `GSE247234` (bulk), `GSE254241` (scRNA) |
| Reference genome & annotation | GRCh38 / GENCODE v29 | Human | GENCODE Release 29 (`gencode.v29.basic.annotation.gtf.gz`) |

## 2. 24-Channel Biological Prior Library (Plus Direct GenePT Cosine in Compositional `Agent-Comb`)

14 context-general channels are active across all backgrounds (`K562`, `RPE1`, `HepG2`, `Norman K562`), and 10 K562-derived channels are enabled only in K562 contexts (masked out in RPE1 and HepG2):

| Family | Channels | Applicability |
| --- | --- | --- |
| **Pathway (4)** | `pathway_go`, `pathway_kegg`, `pathway_reactome`, `pathway_hallmark` | General (all contexts) |
| **PPI (1)** | `ppi_string` | General (all contexts) |
| **Literature (2)** | `lit_genept`, `lit_extri` (+ direct GenePT cosine similarity in `Agent-Comb`) | General (all contexts) |
| **TF Regulation (5)** | `tf_collectri`, `tf_dorothea`, `tf_trrust`, `tf_signor` (general); `tf_chip_k562` (K562-only) | 4 General + 1 K562-only |
| **Foundation Models (9)** | `fm_scgpt`, `fm_geneformer`, `fm_scfoundation` (general token); `*_hidden`, `*_attention` (6 K562-only) | 3 General + 6 K562-only |
| **GRN (3)** | `grn_ppcor`, `grn_grnboost2`, `grn_scenic` | K562-only (3) |

Exact per-background channel applicability masks are included in `splits/single_gene/{k562,rpe1,hepg2}/feature_source.json`.
