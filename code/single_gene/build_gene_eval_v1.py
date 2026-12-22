#!/usr/bin/env python
"""Freeze the gene-benchmark config and build the v1 prior edge tables.

Step 1 writes eval_config_gene_v1.json and a perturbation inventory.
Step 2 writes pathway, TF-target, PPI and literature edges for the
24,864-gene universe. These databases are not K562-specific; they are
the generic prior used for the first (K562-centered) gene graph.
"""

from __future__ import annotations

import csv
import gzip
import json
import os
import pickle
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone

import h5py
import numpy as np

ROOT = "/cluster3/labData/rchen/ePerturb"
H5AD = os.path.join(ROOT, "data/processed/scperturb_norm")
UNIVERSE_PATH = os.path.join(H5AD, "gene_universe.tsv")
HGNC_PATH = os.path.join(ROOT, "data/metadata/hgnc_complete_set.txt")
RAW = os.path.join(ROOT, "data/raw/priors")
OUT = os.path.join(ROOT, "data/processed/priors/k562_v1")
META = os.path.join(ROOT, "data/metadata")
CONFIG_PATH = os.path.join(META, "eval_config_gene_v1.json")
CONFIG_COPY = "/cluster2/huanglab/rchen/ePerturb/eval_config_gene_v1.json"

MIN_DATASETS = 10
STRING_MIN_SCORE = 400
TOPK = 32
MAX_GENESET = 400
INNER_VAL_FRACTION = 0.10
INNER_VAL_SEED = 20261130
PATHWAY_MIN_GENES = 15

CTRL_RE = re.compile(
    r"(^control$|^nan$|^\*$|^multiplet$|non-targeting|nontargeting|"
    r"neg_ctrl|negative control|\(mod\)|^gal4)",
    re.I,
)
SG_RE = re.compile(r"p-sg([A-Za-z0-9]+)-\d+", re.I)
GUIDE_SUFFIX = re.compile(r"g\d+$", re.I)
PLASMID_RE = re.compile(r"p[A-Z]{2}\d+", re.I)

GENE_POOL = [
    ("AdamsonWeissman2016_GSM2406675_10X001.h5ad", "K562"),
    ("AdamsonWeissman2016_GSM2406677_10X005.h5ad", "K562"),
    ("AdamsonWeissman2016_GSM2406681_10X010.h5ad", "K562"),
    ("DatlingerBock2017.h5ad", "Jurkat"),
    ("DatlingerBock2021.h5ad", "Jurkat"),
    ("DixitRegev2016_K562_TFs_13_days.h5ad", "K562"),
    ("DixitRegev2016_K562_TFs_7_days.h5ad", "K562"),
    ("DixitRegev2016_K562_TFs_High_MOI.h5ad", "K562"),
    ("FrangiehIzar2021_RNA.h5ad", "melanocytes"),
    ("NormanWeissman2019_filtered.h5ad", "K562"),
    ("PapalexiSatija2021_eccite_RNA.h5ad", "THP-1"),
    ("ReplogleWeissman2022_K562_essential.h5ad", "K562"),
    ("ReplogleWeissman2022_K562_gwps.h5ad", "K562"),
    ("ReplogleWeissman2022_rpe1.h5ad", "RPE1"),
    ("TianKampmann2019_iPSC.h5ad", "iPSC"),
    ("TianKampmann2021_CRISPRa.h5ad", "iPSC-induced neuron"),
    ("TianKampmann2021_CRISPRi.h5ad", "iPSC-induced neuron"),
]

HOLDOUTS = {
    "adamson2016": {
        "files": [
            "AdamsonWeissman2016_GSM2406675_10X001.h5ad",
            "AdamsonWeissman2016_GSM2406677_10X005.h5ad",
            "AdamsonWeissman2016_GSM2406681_10X010.h5ad",
        ],
        "reason": "Leave out one K562 study. Replogle K562 and Dixit K562 stay in training, so the cell line is still seen.",
    },
    "tian2019_ipsc": {
        "files": ["TianKampmann2019_iPSC.h5ad"],
        "reason": "Leave out a different cell context. Tian 2021 iPSC-derived neuron screens stay in training and are not treated as the same context.",
    },
}

EXCLUDED = [
    {
        "files": [
            "GasperiniShendure2019_atscale.h5ad",
            "GasperiniShendure2019_highMOI.h5ad",
            "GasperiniShendure2019_lowMOI.h5ad",
        ],
        "reason": "Enhancer CRISPRi. Perturbation labels are element coordinates, not gene targets. Used only in the enhancer stage.",
    },
    {
        "files": [
            "SchraivogelSteinmetz2020_TAP_SCREEN__chromosome_11_screen.h5ad",
            "SchraivogelSteinmetz2020_TAP_SCREEN__chromosome_8_screen.h5ad",
        ],
        "reason": "Enhancer TAP-seq. var is guides, not genes.",
    },
    {
        "files": ["XieHon2017.h5ad"],
        "reason": "Combinatorial enhancer/promoter CRISPR. Labels are genomic coordinates.",
    },
    {
        "files": ["McFarlandTsherniak2020.h5ad"],
        "reason": "Mostly drug perturbations across 209 cell lines, with a smaller CRISPR arm. Left out of the v1 gene pool.",
    },
]


def utc_now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def decode(x):
    if isinstance(x, bytes):
        return x.decode()
    return str(x)


def split_field(s):
    s = (s or "").strip().strip('"')
    if not s or s == "-":
        return []
    return [x for x in s.split("|") if x and x != "-"]


def load_universe():
    genes = {}
    with open(UNIVERSE_PATH) as f:
        header = f.readline().rstrip("\n").split("\t")
        idx = {c: i for i, c in enumerate(header)}
        for line in f:
            p = line.rstrip("\n").split("\t")
            # A few symbol cells in gene_universe.tsv contain raw newlines
            # from an upstream pandas dump. Those rows are not >=10 datasets.
            if len(p) < len(header):
                continue
            n = int(p[idx["n_datasets"]])
            if n < MIN_DATASETS:
                continue
            eid = p[idx["ensembl_id"]]
            hgnc = p[idx["gene_symbol_hgnc"]] if idx["gene_symbol_hgnc"] < len(p) else ""
            sym = p[idx["gene_symbol"]] if idx["gene_symbol"] < len(p) else ""
            genes[eid] = hgnc or sym
    return genes


def load_symbol_map():
    approved = {}
    extra = {}
    with open(HGNC_PATH) as f:
        header = f.readline().rstrip("\n").split("\t")
        ix = {c: i for i, c in enumerate(header)}
        rows = []
        for line in f:
            p = line.rstrip("\n").split("\t")
            if len(p) <= ix["ensembl_gene_id"]:
                continue
            eid = p[ix["ensembl_gene_id"]]
            sym = p[ix["symbol"]]
            if not eid or not sym:
                continue
            approved[sym] = eid
            rows.append((eid, p))
        for eid, p in rows:
            aliases = split_field(p[ix["prev_symbol"]]) + split_field(p[ix["alias_symbol"]])
            for a in aliases:
                if a in approved:
                    continue
                if a in extra and extra[a] != eid:
                    extra[a] = None
                else:
                    extra.setdefault(a, eid)
    extra = {k: v for k, v in extra.items() if v}
    return approved, extra


def to_ensembl(symbol, approved, extra, universe):
    eid = approved.get(symbol) or extra.get(symbol)
    if eid and eid in universe:
        return eid
    return None


def parse_genes(name, symbols):
    s = (name or "").strip()
    if not s or CTRL_RE.search(s):
        return [], "control"
    if SG_RE.search(s) or "INTERGENIC" in s or s.startswith("p-sg") or s.startswith("p-INTERGENIC"):
        genes = sorted({g for g in SG_RE.findall(s) if g in symbols})
        return (genes, "ok") if genes else ([], "no_gene")
    genes = []
    for part in re.split(r"[+_]", s):
        if not part or part.lower() in {"tcrlibrary", "only", "mod"}:
            continue
        if part.isdigit() or PLASMID_RE.fullmatch(part):
            continue
        token = part if part in symbols else GUIDE_SUFFIX.sub("", part)
        if token in symbols:
            genes.append(token)
    genes = sorted(set(genes))
    return (genes, "ok") if genes else ([], "no_gene")


def categories_and_counts(path, col):
    with h5py.File(path, "r") as h:
        g = h["obs"][col]
        cats = [decode(x) for x in g["categories"][:]]
        codes = g["codes"][:]
    bc = np.bincount(codes[codes >= 0], minlength=len(cats))
    return cats, bc


def write_tsv(path, rows, header):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with gzip.open(path, "wt") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)
    print(f"wrote {path} rows={len(rows)}", flush=True)


def run_inventory(universe, approved, extra):
    symbols = set(approved) | set(extra)
    os.makedirs(META, exist_ok=True)
    inv_path = os.path.join(META, "gene_perturbation_inventory.tsv.gz")
    header = [
        "file", "cell_context", "perturbation", "n_cells", "n_genes",
        "genes_symbol", "genes_ensembl", "parse_status",
    ]
    summary = {}
    single = defaultdict(set)  # file -> ensembl set of single-gene perts
    rows_n = 0
    with gzip.open(inv_path, "wt") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n")
        w.writerow(header)
        for fn, ctx in GENE_POOL:
            cats, bc = categories_and_counts(os.path.join(H5AD, fn), "perturbation")
            st = Counter()
            for name, n in zip(cats, bc):
                genes, status = parse_genes(name, symbols)
                eids = []
                for g in genes:
                    eid = to_ensembl(g, approved, extra, universe)
                    if eid:
                        eids.append(eid)
                eids = sorted(set(eids))
                if status == "ok" and not eids:
                    status = "not_in_universe"
                st[status] += 1
                if status == "ok" and len(eids) == 1:
                    single[fn].add(eids[0])
                w.writerow([fn, ctx, name, int(n), len(eids), ";".join(genes), ";".join(eids), status])
                rows_n += 1
            summary[fn] = {
                "cell_context": ctx,
                "n_labels": int(len(cats)),
                "n_cells": int(bc.sum()),
                "parse_status_counts": dict(st),
                "n_single_genes_in_universe": len(single[fn]),
            }
            print(fn, summary[fn]["parse_status_counts"], "single", len(single[fn]), flush=True)
    print("inventory", inv_path, "rows", rows_n, flush=True)
    return summary, single, inv_path


def training_files(split_id):
    held = set(HOLDOUTS[split_id]["files"])
    return [fn for fn, _ in GENE_POOL if fn not in held]


def hallmark_eligibility(single, membership):
    """membership: geneset -> set of ensembl."""
    rows = []
    for split_id in HOLDOUTS:
        measured = set()
        for fn in training_files(split_id):
            measured |= single.get(fn, set())
        for name, genes in membership.items():
            hit = genes & measured
            rows.append((
                split_id, name, len(genes), len(hit),
                int(len(hit) >= PATHWAY_MIN_GENES),
            ))
    path = os.path.join(META, "hallmark_holdout_eligibility.tsv.gz")
    write_tsv(
        path,
        rows,
        ["split", "geneset", "n_genes_in_universe", "n_single_gene_measured_in_train", "eligible"],
    )
    by = defaultdict(lambda: [0, 0])
    for split_id, _, _, _, ok in rows:
        by[split_id][0] += 1
        by[split_id][1] += ok
    return path, {k: {"n_genesets": v[0], "n_eligible": v[1]} for k, v in by.items()}


def write_config(universe, summary, inv_path, elig_path, elig_summary):
    pool = []
    for fn, ctx in GENE_POOL:
        role = "train_unless_held_out"
        splits = [s for s, spec in HOLDOUTS.items() if fn in spec["files"]]
        pool.append({
            "file": fn,
            "cell_context": ctx,
            "holdout_splits": splits,
            "inventory": summary[fn],
        })
    cfg = {
        "name": "gene_eval_v1",
        "frozen": True,
        "frozen_at": utc_now(),
        "proposal": "proposal_main_v2.md sections 5 and 7",
        "change_policy": "Do not edit this file in place. A change of universe, split, threshold, seed or prior-construction cutoff is a new version.",
        "gene_id": "ensembl_id",
        "gene_universe": {
            "path": UNIVERSE_PATH,
            "rule": f"n_datasets >= {MIN_DATASETS} among the 22 gene-level normalized h5ad files",
            "n_rows": 24864,
            "n_genes": len(universe),
            "note": "gene_universe.tsv has 24,864 rows at this cutoff and 24,781 unique Ensembl IDs. 83 IDs are repeated. The frozen universe is the unique IDs.",
        },
        "gene_pool": pool,
        "excluded_from_gene_benchmark": EXCLUDED,
        "holdout_dataset_splits": [
            {"id": k, **v, "note": "One split at a time. The other holdout stays in training."}
            for k, v in HOLDOUTS.items()
        ],
        "perturbation_parser": {
            "column": "perturbation",
            "control_regex": CTRL_RE.pattern,
            "dixit": "extract p-sgGENE-N; INTERGENIC is not a gene",
            "papalexi": "strip a trailing g<digits> guide suffix",
            "adamson": "GENE or GENE_GENE then a plasmid token pXX###; (mod) and neg_ctrl are controls",
            "combo": "more than one HGNC symbol means a combinatorial perturbation",
            "id_map": "approved HGNC symbol, else previous/alias symbol if unambiguous, then keep only ensembl ids inside the universe",
            "inventory": inv_path,
        },
        "pathway_holdout": {
            "collection": "MSigDB Hallmark 2020 via Enrichr",
            "raw": os.path.join(RAW, "MSigDB_Hallmark_2020.txt"),
            "unit": "one Hallmark gene set at a time",
            "min_single_gene_perturbations": PATHWAY_MIN_GENES,
            "count_rule": "A gene counts only if some training profile is a single-gene perturbation of that gene. Combinatorial profiles do not add their member genes to this count.",
            "sample_rule": "If any gene in a combinatorial perturbation is in the held-out set, that profile is in neither training nor test.",
            "mask_rule": "On this split, drop every pathway edge (GO BP, Reactome, KEGG, Hallmark) that has either endpoint in the held-out gene set.",
            "eligibility_table": elig_path,
            "eligibility_summary": elig_summary,
        },
        "labels": {
            "value": "pseudobulk log2 fold-change versus the dataset control profiles",
            "default_significance": {
                "abs_log2fc_min": 0.25,
                "fdr_max": 0.05,
                "use_dataset_paper_threshold_when_the_paper_states_one": True,
            },
            "predicted_unchanged_if_abs_log2fc_below": 0.05,
            "direction_consistency_min_significant_genes": 20,
        },
        "metrics": {
            "computed_on": "the frozen gene universe",
            "per_perturbation": ["pearson", "spearman", "sign_consistency_on_significant_genes", "three_class_accuracy"],
            "headline": "median across perturbations of per-perturbation Pearson",
            "also_report": "mean, and the median of the other three metrics",
        },
        "inner_validation": {
            "fraction": INNER_VAL_FRACTION,
            "of": "training perturbations, stratified by dataset",
            "seed": INNER_VAL_SEED,
            "used_for": "Agent-only propagation depth and scale",
            "must_not_overlap": "either holdout split",
        },
        "models": {
            "retrain_on_the_training_split": ["GEARS", "CPA", "Scouter", "biolord", "CellOracle", "scGen"],
            "frozen_checkpoint_direct_prediction": ["scFoundation", "scGPT", "Geneformer", "State"],
            "no_new_head_fit_on_our_labels_for_foundation_models": True,
        },
        "ablation": ["full", "coding_agent_only", "post_training_only"],
        "prior_construction": {
            "output_dir": OUT,
            "applies_to": "generic prior used for the K562-centered gene graph; not computed from K562 expression",
            "string_min_score": STRING_MIN_SCORE,
            "string_channels": ["experimental", "database"],
            "pathway_topk": TOPK,
            "pathway_pairwise_max_geneset_size": MAX_GENESET,
            "genept_topk": TOPK,
            "genept_embedding": "GenePT text-embedding-ada-002, Zenodo 10833191",
            "go_bp_includes_iea": True,
            "go_bp_excludes": ["NOT qualifiers", "ND evidence", "non-biological-process aspects"],
        },
    }
    text = json.dumps(cfg, indent=2, ensure_ascii=False) + "\n"
    for path in (CONFIG_PATH, CONFIG_COPY):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            f.write(text)
        print("config", path, flush=True)
    return cfg


def read_enrichr(path):
    sets = []
    with open(path) as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if not parts or not parts[0]:
                continue
            genes = [g for g in parts[1:] if g]
            sets.append((parts[0], genes))
    return sets


def topk_from_sets(gene_to_terms, k, max_size):
    term_to_genes = defaultdict(list)
    for g, terms in gene_to_terms.items():
        for t in terms:
            term_to_genes[t].append(g)
    term_to_genes = {t: gs for t, gs in term_to_genes.items() if 1 < len(gs) <= max_size}
    filtered = {
        g: {t for t in terms if t in term_to_genes}
        for g, terms in gene_to_terms.items()
    }
    edges = []
    for g, terms in filtered.items():
        if not terms:
            continue
        counts = Counter()
        for t in terms:
            for h in term_to_genes[t]:
                if h != g:
                    counts[h] += 1
        na = len(terms)
        scored = []
        for h, inter in counts.items():
            nb = len(filtered[h])
            if nb == 0:
                continue
            scored.append((inter / (na + nb - inter), h))
        scored.sort(key=lambda x: (-x[0], x[1]))
        for score, h in scored[:k]:
            edges.append((g, h, round(float(score), 6)))
    return edges


def membership_rows(sets, approved, extra, universe, source):
    """sets: list of (geneset_id, geneset_name, [symbols or ensembl]). ids_are_ensembl flag via startswith ENSG."""
    gene_to_terms = defaultdict(set)
    rows = []
    n_in = 0
    for gid, name, genes in sets:
        kept = []
        for g in genes:
            if g.startswith("ENSG"):
                eid = g if g in universe else None
            else:
                eid = to_ensembl(g, approved, extra, universe)
            if eid:
                kept.append(eid)
        kept = sorted(set(kept))
        n_in += len(kept)
        for eid in kept:
            gene_to_terms[eid].add(gid)
            rows.append((eid, universe[eid], gid, name, source, "membership", 0))
    return rows, gene_to_terms, n_in


MEM_HEADER = ["ensembl_id", "symbol", "geneset_id", "geneset_name", "source", "edge_type", "sign"]
TOPK_HEADER = ["gene_a", "gene_b", "sign", "score", "edge_type", "source", "directed", "evidence"]


def emit_pathway(tag, sets, approved, extra, universe, source):
    rows, gene_to_terms, n_in = membership_rows(sets, approved, extra, universe, source)
    write_tsv(os.path.join(OUT, f"pathway_{tag}_membership.tsv.gz"), rows, MEM_HEADER)
    edges = [
        (a, b, 0, score, "pathway_topk", source, 0, "jaccard_of_genesets_capped")
        for a, b, score in topk_from_sets(gene_to_terms, TOPK, MAX_GENESET)
    ]
    write_tsv(os.path.join(OUT, f"pathway_{tag}_topk.tsv.gz"), edges, TOPK_HEADER)
    return {
        "n_genesets": len(sets),
        "n_membership_rows": len(rows),
        "n_gene_annotations_in_universe": n_in,
        "n_topk_edges": len(edges),
    }


def read_goa(path, universe, approved, extra):
    # group by (ensembl, go_id)
    acc = {}
    names = {}
    with gzip.open(path, "rt") as f:
        for line in f:
            if not line or line[0] == "!":
                continue
            p = line.rstrip("\n").split("\t")
            if len(p) < 13:
                continue
            qual, go, evidence, aspect, taxon = p[3], p[4], p[6], p[8], p[12]
            if aspect != "P" or evidence == "ND" or "NOT" in qual:
                continue
            if "taxon:9606" not in taxon:
                continue
            eid = to_ensembl(p[2], approved, extra, universe)
            if not eid:
                continue
            key = (eid, go)
            slot = acc.setdefault(key, set())
            slot.add(evidence)
            names.setdefault(go, go)
    sets_by_go = defaultdict(list)
    for (eid, go), ev in acc.items():
        sets_by_go[go].append(eid)
    # membership directly from ensembl
    rows = []
    gene_to_terms = defaultdict(set)
    for (eid, go), ev in acc.items():
        gene_to_terms[eid].add(go)
        rows.append((eid, universe[eid], go, go, "GO_BP", "membership", 0))
    return rows, gene_to_terms, len(sets_by_go)


def read_reactome(path, universe):
    sets = defaultdict(list)
    names = {}
    with open(path) as f:
        for line in f:
            p = line.rstrip("\n").split("\t")
            if len(p) < 6 or p[5] != "Homo sapiens":
                continue
            eid = p[0].split(".")[0]
            if not eid.startswith("ENSG") or eid not in universe:
                continue
            sets[p[1]].append(eid)
            names[p[1]] = p[3]
    built = [(gid, names[gid], genes) for gid, genes in sets.items()]
    return built


def boolish(x):
    return str(x).strip().lower() in {"true", "1", "yes"}


def reg_sign(stim, inhib):
    s, i = boolish(stim), boolish(inhib)
    if s and not i:
        return 1
    if i and not s:
        return -1
    return 0


def load_omnipath(path):
    with open(path) as f:
        reader = csv.DictReader(f, delimiter="\t")
        return list(reader), reader.fieldnames


def emit_tf_table(rows, path):
    write_tsv(
        path,
        rows,
        ["gene_a", "gene_b", "sign", "score", "edge_type", "source", "directed", "evidence"],
    )


def build_collectri(path, approved, extra, universe):
    recs, _ = load_omnipath(path)
    full = {}
    extri = {}
    for r in recs:
        a = to_ensembl(r.get("source_genesymbol", ""), approved, extra, universe)
        b = to_ensembl(r.get("target_genesymbol", ""), approved, extra, universe)
        if not a or not b or a == b:
            continue
        sign = reg_sign(r.get("is_stimulation"), r.get("is_inhibition"))
        sources = r.get("sources") or ""
        refs = r.get("references") or ""
        key = (a, b)
        slot = full.setdefault(key, {"sign": set(), "sources": set(), "refs": set()})
        slot["sign"].add(sign)
        slot["sources"].update(x for x in sources.split(";") if x)
        slot["refs"].update(x for x in refs.split(";") if x)
        if "ExTRI" in sources:
            es = extri.setdefault(key, {"sign": set(), "refs": set()})
            es["sign"].add(sign)
            es["refs"].update(x for x in refs.split(";") if x)
    def pack(store, source, edge_type):
        out = []
        for (a, b), slot in store.items():
            signs = slot["sign"]
            sign = next(iter(signs)) if len(signs) == 1 else 0
            evid = ";".join(sorted(slot.get("sources") or slot.get("refs") or []))
            if "refs" in slot and slot["refs"] and source.startswith("ExTRI"):
                evid = ";".join(sorted(slot["refs"]))
            out.append((a, b, sign, float(len(slot.get("sources") or slot.get("refs") or [1])),
                        edge_type, source, 1, evid[:2000]))
        return out
    full_rows = pack(full, "CollecTRI", "tf_target")
    extri_rows = []
    for (a, b), slot in extri.items():
        signs = slot["sign"]
        sign = next(iter(signs)) if len(signs) == 1 else 0
        extri_rows.append((a, b, sign, float(max(1, len(slot["refs"]))),
                           "literature", "ExTRI", 1, ";".join(sorted(slot["refs"]))[:2000]))
    emit_tf_table(full_rows, os.path.join(OUT, "tf_collectri.tsv.gz"))
    emit_tf_table(extri_rows, os.path.join(OUT, "literature_extri.tsv.gz"))
    return {"collectri_edges": len(full_rows), "extri_edges": len(extri_rows)}


def build_dorothea(path, approved, extra, universe):
    recs, fields = load_omnipath(path)
    level_key = None
    for cand in ("dorothea_level", "dorothea_levels", "extra_attrs"):
        if fields and cand in fields:
            level_key = cand
            break
    score_of = {"A": 2.0, "B": 1.0}
    acc = {}
    skipped_level = 0
    for r in recs:
        level = (r.get(level_key) or "").strip() if level_key else ""
        if level and level not in score_of:
            skipped_level += 1
            continue
        a = to_ensembl(r.get("source_genesymbol", ""), approved, extra, universe)
        b = to_ensembl(r.get("target_genesymbol", ""), approved, extra, universe)
        if not a or not b or a == b:
            continue
        sign = reg_sign(r.get("is_stimulation"), r.get("is_inhibition"))
        src = r.get("sources") or ""
        # level sometimes sits inside sources, e.g. DoRothEA_A
        if not level:
            if "DoRothEA_A" in src or src.endswith("_A"):
                level = "A"
            elif "DoRothEA_B" in src or "level_B" in src:
                level = "B"
        if level and level not in score_of:
            skipped_level += 1
            continue
        key = (a, b)
        acc.setdefault(key, {"sign": set(), "level": set(), "sources": set()})
        acc[key]["sign"].add(sign)
        if level:
            acc[key]["level"].add(level)
        acc[key]["sources"].update(x for x in src.split(";") if x)
    rows = []
    for (a, b), slot in acc.items():
        signs = slot["sign"]
        sign = next(iter(signs)) if len(signs) == 1 else 0
        levels = "".join(sorted(slot["level"])) or "AB_unspecified"
        score = max((score_of[x] for x in slot["level"]), default=1.0)
        rows.append((a, b, sign, score, "tf_target", "DoRothEA_AB", 1,
                     levels + "|" + ";".join(sorted(slot["sources"]))[:1500]))
    emit_tf_table(rows, os.path.join(OUT, "tf_dorothea_AB.tsv.gz"))
    return {"dorothea_edges": len(rows), "dorothea_rows_skipped_for_level": skipped_level,
            "dorothea_fields": fields}


def _sources_has_signor(sources: str) -> bool:
    for part in (sources or "").split(";"):
        part = part.strip()
        if part == "SIGNOR" or part.startswith("SIGNOR_"):
            return True
    return False


def build_signor_transcriptional(path, approved, extra, universe):
    recs, _ = load_omnipath(path)
    acc = {}
    skipped = 0
    for r in recs:
        sources = r.get("sources") or ""
        if not _sources_has_signor(sources):
            skipped += 1
            continue
        a = to_ensembl(r.get("source_genesymbol", ""), approved, extra, universe)
        b = to_ensembl(r.get("target_genesymbol", ""), approved, extra, universe)
        if not a or not b or a == b:
            continue
        sign = reg_sign(r.get("is_stimulation"), r.get("is_inhibition"))
        refs = r.get("references") or ""
        signor_refs = [x for x in refs.split(";") if x.startswith("SIGNOR:")]
        key = (a, b)
        slot = acc.setdefault(key, {"sign": set(), "refs": set()})
        slot["sign"].add(sign)
        slot["refs"].update(signor_refs or [x for x in refs.split(";") if x][:3])
    rows = []
    for (a, b), slot in acc.items():
        signs = slot["sign"]
        sign = next(iter(signs)) if len(signs) == 1 else 0
        rows.append((a, b, sign, float(max(1, len(slot["refs"]))), "tf_target",
                     "SIGNOR_transcriptional", 1, ";".join(sorted(slot["refs"]))[:2000]))
    out = os.path.join(OUT, "tf_signor_transcriptional.tsv.gz")
    emit_tf_table(rows, out)
    return {"signor_transcriptional_edges": len(rows), "signor_rows_skipped_no_signor_tag": skipped}


def _chip_atlas_k562_tf_list():
    import json
    import urllib.request

    cache = os.path.join(RAW, "chipatlas_k562_tf_antigens.json")
    if os.path.exists(cache):
        with open(cache) as f:
            data = json.load(f)
        return [x["id"] for x in data if x.get("id") and x["id"] != "-"]
    url = (
        "https://chip-atlas.org/data/chip_antigen"
        "?genome=hg38&agClass=TFs%20and%20others&clClass=Blood&clSubClass=K-562"
    )
    with urllib.request.urlopen(url, timeout=120) as resp:
        data = json.load(resp)
    with open(cache, "w") as f:
        json.dump(data, f, indent=0)
    return [x["id"] for x in data if x.get("id") and x["id"] != "-"]


def _parse_chipatlas_k562_targets(tf, text, approved, extra, universe, top_n=100, min_score=800):
    import csv
    import io

    reader = csv.reader(io.StringIO(text), delimiter="\t")
    header = next(reader, None)
    if not header:
        return []
    kidx = [i for i, c in enumerate(header) if "|K-562" in c or "|K562" in c]
    if not kidx:
        return []
    tf_eid = to_ensembl(tf, approved, extra, universe)
    if not tf_eid:
        return []
    scored = []
    for row in reader:
        if not row:
            continue
        gene = row[0].strip()
        if not gene:
            continue
        try:
            mx = max(float(row[j] or 0) for j in kidx)
        except (ValueError, IndexError):
            continue
        if mx < min_score:
            continue
        tgt = to_ensembl(gene, approved, extra, universe)
        if not tgt or tgt == tf_eid:
            continue
        scored.append((tgt, mx))
    scored.sort(key=lambda x: -x[1])
    scored = scored[:top_n]
    return [(tf_eid, tgt, 0, round(float(mx), 2), "chip_tf_target", "ChIP_Atlas_K562", 1,
             f"antigen={tf};distance=5kb;macs2_max={mx}") for tgt, mx in scored]


def build_k562_chip_atlas(approved, extra, universe):
    import urllib.error
    import urllib.parse
    import urllib.request
    from concurrent.futures import ThreadPoolExecutor, as_completed

    tfs = _chip_atlas_k562_tf_list()
    base = "https://chip-atlas.dbcls.jp/data/hg38/target"
    cache_dir = os.path.join(RAW, "chipatlas_hg38_target5_cache")
    os.makedirs(cache_dir, exist_ok=True)
    acc = {}
    n_ok = 0
    n_miss = 0
    n_fail = 0
    n_cached = 0

    def cache_path(tf):
        safe = re.sub(r"[^A-Za-z0-9._-]+", "_", tf).strip("_") or "unknown"
        return os.path.join(cache_dir, f"{safe}.5.tsv")

    def fetch(tf):
        cpath = cache_path(tf)
        if os.path.isfile(cpath) and os.path.getsize(cpath) > 0:
            try:
                with open(cpath, encoding="utf-8", errors="replace") as f:
                    return tf, f.read(), "cached"
            except OSError as e:
                return tf, None, str(e)[:80]
        url = f"{base}/{urllib.parse.quote(tf, safe='')}.5.tsv"
        req = urllib.request.Request(url, headers={"User-Agent": "ePerturb/1.0"})
        try:
            with urllib.request.urlopen(req, timeout=90) as resp:
                raw = resp.read(80_000_000)
            text = raw.decode("utf-8", "replace")
            tmp = cpath + ".part"
            with open(tmp, "wb") as f:
                f.write(raw)
            os.replace(tmp, cpath)
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return tf, None, "404"
            return tf, None, f"http_{e.code}"
        except Exception as e:
            return tf, None, str(e)[:80]
        return tf, text, "ok"

    workers = 4
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = {pool.submit(fetch, tf): tf for tf in tfs}
        done = 0
        for fut in as_completed(futs):
            done += 1
            tf, text, status = fut.result()
            if status in {"ok", "cached"} and text:
                if status == "cached":
                    n_cached += 1
                else:
                    n_ok += 1
                for row in _parse_chipatlas_k562_targets(tf, text, approved, extra, universe):
                    key = (row[0], row[1])
                    prev = acc.get(key)
                    if prev is None or row[3] > prev[3]:
                        acc[key] = row
            elif status == "404":
                n_miss += 1
            else:
                n_fail += 1
            if done % 10 == 0 or done == len(tfs):
                print(
                    f"chip_atlas {done}/{len(tfs)} ok={n_ok} cached={n_cached} "
                    f"miss={n_miss} err={n_fail}",
                    flush=True,
                )

    rows = list(acc.values())
    out = os.path.join(OUT, "chip_k562_atlas_tf_target.tsv.gz")
    emit_tf_table(rows, out)
    return {
        "chip_atlas_k562_tf_antigens": len(tfs),
        "chip_atlas_tfs_with_target_tsv": n_ok,
        "chip_atlas_tfs_read_from_cache": n_cached,
        "chip_atlas_tfs_missing_tsv": n_miss,
        "chip_atlas_fetch_errors": n_fail,
        "chip_atlas_cache_dir": cache_dir,
        "chip_k562_edges": len(rows),
    }


def build_channel2_extras(approved, extra, universe, *, chip_only=False):
    qc = {}
    if not chip_only:
        signor_path = os.path.join(RAW, "signor_transcriptional.tsv")
        if not os.path.exists(signor_path):
            raise SystemExit(f"missing {signor_path}")
        qc.update(build_signor_transcriptional(signor_path, approved, extra, universe))
    qc.update(build_k562_chip_atlas(approved, extra, universe))
    qc_path = os.path.join(OUT, "qc_priors.json")
    prior = {}
    if os.path.exists(qc_path):
        with open(qc_path) as f:
            prior = json.load(f)
    prior.update(qc)
    prior["channel2_extras_built_at"] = utc_now()
    with open(qc_path, "w") as f:
        json.dump(prior, f, indent=2)
    print(json.dumps(qc, indent=2), flush=True)
    return qc


def build_trrust(path, approved, extra, universe):
    mode_sign = {"Activation": 1, "Repression": -1, "Unknown": 0}
    acc = {}
    with open(path) as f:
        for line in f:
            p = line.rstrip("\n").split("\t")
            if len(p) < 4:
                continue
            a = to_ensembl(p[0], approved, extra, universe)
            b = to_ensembl(p[1], approved, extra, universe)
            if not a or not b or a == b:
                continue
            sign = mode_sign.get(p[2], 0)
            pmids = [x for x in p[3].split(";") if x]
            slot = acc.setdefault((a, b), {"sign": set(), "pmid": set()})
            slot["sign"].add(sign)
            slot["pmid"].update(pmids)
    rows = []
    for (a, b), slot in acc.items():
        signs = slot["sign"]
        sign = next(iter(signs)) if len(signs) == 1 else 0
        rows.append((a, b, sign, float(len(slot["pmid"])), "tf_target", "TRRUST", 1,
                     ";".join(sorted(slot["pmid"]))))
    emit_tf_table(rows, os.path.join(OUT, "tf_trrust.tsv.gz"))
    return {"trrust_edges": len(rows)}


def build_string(info_path, links_path, approved, extra, universe):
    string_to_eid = {}
    with gzip.open(info_path, "rt") as f:
        f.readline()
        for line in f:
            p = line.rstrip("\n").split("\t")
            if len(p) < 2:
                continue
            eid = to_ensembl(p[1], approved, extra, universe)
            if eid:
                string_to_eid[p[0]] = eid
    acc = {}
    n_read = 0
    n_keep = 0
    with gzip.open(links_path, "rt") as f:
        header = f.readline().lstrip("#").rstrip("\n").split()
        # expected names
        col = {c: i for i, c in enumerate(header)}
        ie = col.get("experimental")
        idb = col.get("database")
        if ie is None or idb is None:
            raise SystemExit(f"unexpected STRING header: {header}")
        for line in f:
            n_read += 1
            p = line.split()
            exp = int(p[ie])
            db = int(p[idb])
            if exp < STRING_MIN_SCORE and db < STRING_MIN_SCORE:
                continue
            a = string_to_eid.get(p[0])
            b = string_to_eid.get(p[1])
            if not a or not b or a == b:
                continue
            if a > b:
                a, b = b, a
            n_keep += 1
            slot = acc.setdefault((a, b), [0, 0])
            if exp > slot[0]:
                slot[0] = exp
            if db > slot[1]:
                slot[1] = db
    rows = []
    for (a, b), (exp, db) in acc.items():
        score = max(exp, db) / 1000.0
        rows.append((a, b, 0, round(score, 4), "ppi", "STRING", 0,
                     f"experimental={exp};database={db}"))
    emit_tf_table(rows, os.path.join(OUT, "ppi_string_experimental_database.tsv.gz"))
    return {"string_links_read": n_read, "string_links_passing_score_and_universe": n_keep,
            "string_edges": len(rows), "string_proteins_mapped_into_universe": len(string_to_eid)}


def build_genept(zip_path, universe, approved, extra):
    import zipfile
    pickle_name = None
    with zipfile.ZipFile(zip_path) as zf:
        names = zf.namelist()
        for n in names:
            if n.endswith("GenePT_gene_embedding_ada_text.pickle"):
                pickle_name = n
                break
        if pickle_name is None:
            raise SystemExit(f"ada pickle not in {names}")
        dest = os.path.join(RAW, "GenePT_gene_embedding_ada_text.pickle")
        if not os.path.exists(dest):
            with zf.open(pickle_name) as src, open(dest, "wb") as out:
                out.write(src.read())
    with open(os.path.join(RAW, "GenePT_gene_embedding_ada_text.pickle"), "rb") as f:
        raw = pickle.load(f)
    ids = []
    vecs = []
    missing = 0
    for eid, sym in universe.items():
        v = raw.get(sym) 
        if v is None:
            v = raw.get(sym.upper())
        if v is None:
            missing += 1
            continue
        ids.append(eid)
        vecs.append(np.asarray(v, dtype=np.float32))
    del raw
    X = np.vstack(vecs)
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    norms[norms == 0] = 1
    X /= norms
    rows = []
    bs = 512
    n = X.shape[0]
    for i in range(0, n, bs):
        sim = X[i:i + bs] @ X.T
        for r in range(sim.shape[0]):
            sim[r, i + r] = -np.inf
        idx = np.argpartition(-sim, TOPK, axis=1)[:, :TOPK]
        for r in range(sim.shape[0]):
            cols = idx[r]
            order = np.argsort(-sim[r, cols])
            for c in cols[order]:
                rows.append((ids[i + r], ids[c], 0, round(float(sim[r, c]), 6),
                             "literature_similarity", "GenePT_ada002", 0, "cosine"))
        print(f"genept {min(i+bs, n)}/{n}", flush=True)
    emit_tf_table(rows, os.path.join(OUT, "literature_genept_topk.tsv.gz"))
    return {"genept_genes_with_embedding": len(ids), "genept_genes_missing": missing,
            "genept_edges": len(rows), "genept_dim": int(X.shape[1])}


def build_priors():
    universe = load_universe()
    approved, extra = load_symbol_map()
    os.makedirs(OUT, exist_ok=True)
    qc = {"built_at": utc_now(), "n_universe": len(universe)}

    hallmark = read_enrichr(os.path.join(RAW, "MSigDB_Hallmark_2020.txt"))
    qc["hallmark"] = emit_pathway(
        "hallmark",
        [(n, n, genes) for n, genes in hallmark],
        approved, extra, universe, "MSigDB_Hallmark_2020",
    )
    kegg = read_enrichr(os.path.join(RAW, "KEGG_2021_Human.txt"))
    qc["kegg"] = emit_pathway(
        "kegg",
        [(n, n, genes) for n, genes in kegg],
        approved, extra, universe, "KEGG_2021_Human",
    )

    go_rows, go_terms, n_go = read_goa(os.path.join(RAW, "goa_human.gaf.gz"), universe, approved, extra)
    write_tsv(os.path.join(OUT, "pathway_go_bp_membership.tsv.gz"), go_rows, MEM_HEADER)
    go_edges = [
        (a, b, 0, score, "pathway_topk", "GO_BP", 0, "jaccard_of_genesets_capped")
        for a, b, score in topk_from_sets(go_terms, TOPK, MAX_GENESET)
    ]
    write_tsv(os.path.join(OUT, "pathway_go_bp_topk.tsv.gz"), go_edges, TOPK_HEADER)
    qc["go_bp"] = {"n_terms_with_universe_gene": n_go, "n_membership_rows": len(go_rows),
                   "n_topk_edges": len(go_edges)}

    reactome = read_reactome(os.path.join(RAW, "Ensembl2Reactome_All_Levels.txt"), universe)
    # already ensembl
    rows = []
    gene_to_terms = defaultdict(set)
    for gid, name, genes in reactome:
        for eid in sorted(set(genes)):
            gene_to_terms[eid].add(gid)
            rows.append((eid, universe[eid], gid, name, "Reactome", "membership", 0))
    write_tsv(os.path.join(OUT, "pathway_reactome_membership.tsv.gz"), rows, MEM_HEADER)
    r_edges = [
        (a, b, 0, score, "pathway_topk", "Reactome", 0, "jaccard_of_genesets_capped")
        for a, b, score in topk_from_sets(gene_to_terms, TOPK, MAX_GENESET)
    ]
    write_tsv(os.path.join(OUT, "pathway_reactome_topk.tsv.gz"), r_edges, TOPK_HEADER)
    qc["reactome"] = {"n_pathways": len(reactome), "n_membership_rows": len(rows),
                      "n_topk_edges": len(r_edges)}

    qc.update(build_collectri(os.path.join(RAW, "collectri.tsv"), approved, extra, universe))
    qc.update(build_dorothea(os.path.join(RAW, "dorothea_AB.tsv"), approved, extra, universe))
    qc.update(build_trrust(os.path.join(RAW, "trrust_rawdata.human.tsv"), approved, extra, universe))
    qc.update(build_string(
        os.path.join(RAW, "9606.protein.info.v12.0.txt.gz"),
        os.path.join(RAW, "9606.protein.links.detailed.v12.0.txt.gz"),
        approved, extra, universe,
    ))
    genept_zip = os.path.join(RAW, "GenePT_emebdding_v2.zip")
    import zipfile
    try:
        with zipfile.ZipFile(genept_zip) as zf:
            bad = zf.testzip()
        if bad is not None:
            raise zipfile.BadZipFile(bad)
        qc.update(build_genept(genept_zip, universe, approved, extra))
    except Exception as exc:
        qc["genept"] = {"status": "skipped", "error": str(exc)}
        print("GENEPT_SKIPPED", exc, flush=True)

    qc_path = os.path.join(OUT, "qc_priors.json")
    with open(qc_path, "w") as f:
        json.dump(qc, f, indent=2)
    print(json.dumps(qc, indent=2)[:4000], flush=True)
    return qc


def main():
    import sys
    cmd = sys.argv[1] if len(sys.argv) > 1 else "inventory"
    universe = load_universe()
    print("universe", len(universe), flush=True)
    approved, extra = load_symbol_map()
    if cmd in {"inventory", "all"}:
        summary, single, inv_path = run_inventory(universe, approved, extra)
        # eligibility needs hallmark file
        hpath = os.path.join(RAW, "MSigDB_Hallmark_2020.txt")
        if os.path.exists(hpath) and os.path.getsize(hpath) > 0:
            sets = []
            for name, genes in read_enrichr(hpath):
                eids = {to_ensembl(g, approved, extra, universe) for g in genes}
                eids.discard(None)
                sets.append((name, eids))
            membership = dict(sets)
            elig_path, elig_summary = hallmark_eligibility(single, membership)
        else:
            elig_path, elig_summary = None, {}
        write_config(universe, summary, inv_path, elig_path, elig_summary)
    if cmd in {"priors", "all"}:
        build_priors()
    if cmd == "genept":
        universe = load_universe()
        approved, extra = load_symbol_map()
        print(build_genept(os.path.join(RAW, "GenePT_emebdding_v2.zip"), universe, approved, extra))
    if cmd == "channel2":
        os.makedirs(OUT, exist_ok=True)
        build_channel2_extras(approved, extra, universe)
    if cmd == "channel2_chip":
        os.makedirs(OUT, exist_ok=True)
        build_channel2_extras(approved, extra, universe, chip_only=True)


if __name__ == "__main__":
    main()
