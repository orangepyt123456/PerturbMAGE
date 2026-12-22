#!/usr/bin/env python
"""Extract frozen foundation-model gene embeddings (v2 §4.6, §7.4).

Smoke / trial defaults: 512 genes, token cosine top-k edges, no weight updates.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import os
import pickle
import re
import sys
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import h5py
import numpy as np

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

from build_gene_eval_v1 import (  # noqa: E402
    CTRL_RE,
    GENE_POOL,
    H5AD,
    MIN_DATASETS,
    ROOT,
    TOPK_HEADER,
    UNIVERSE_PATH,
    decode,
    emit_tf_table,
    load_symbol_map,
    load_universe,
    to_ensembl,
    utc_now,
    write_tsv,
)

OUT = os.path.join(ROOT, "data/processed/priors/k562_v1/fm_embeddings/gene_v1")
QC_PATH = os.path.join(OUT, "qc_fm_embeddings.json")

K562_FILES = [fn for fn, ctx in GENE_POOL if ctx == "K562"]

# Official / mirror download targets (proposal §4.6, §7.4).
MODEL_DOWNLOADS = {
    "geneformer": {
        "ckpt_hf": "ctheodoris/Geneformer",
        "ckpt_files": ["config.json", "model.safetensors"],
        "dict_hf": "ctheodoris/Geneformer",
        "dict_glob": "geneformer/gene_dictionaries_30m/*",
        "urls": [
            "https://huggingface.co/ctheodoris/Geneformer",
            "https://huggingface.co/ctheodoris/Geneformer/tree/main/geneformer/gene_dictionaries_30m",
        ],
        "local_dir": os.path.join(ROOT, "models/geneformer"),
    },
    "scgpt": {
        "hf_repo": "tdc/scGPT",
        "official": "https://github.com/bowang-lab/scGPT",
        "vocab_url": (
            "https://raw.githubusercontent.com/"
            "bowang-lab/scGPT/main/scgpt/tokenizer/default_gene_vocab.json"
        ),
        "urls": [
            "https://huggingface.co/tdc/scGPT",
            "https://github.com/bowang-lab/scGPT/tree/main/examples",
        ],
        "local_dir": os.path.join(ROOT, "models/scgpt_tdc"),
    },
    "scfoundation": {
        "hf_repo": "perturblab/scfoundation-gene",
        "official": "https://github.com/biomap-research/scFoundation",
        "genemap_url": (
            "https://raw.githubusercontent.com/"
            "biomap-research/scFoundation/main/model/OS_scRNA_gene_index.19264.tsv"
        ),
        "urls": [
            "https://huggingface.co/perturblab/scfoundation-gene",
            "https://huggingface.co/genbio-ai/scFoundation",
        ],
        "local_dir": os.path.join(ROOT, "models/scfoundation_gene"),
    },
}

TOPK_HEADER_FM = TOPK_HEADER


def utc_now_iso():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def ensure_parent(path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)


def download_url(url: str, dest: str, timeout: int = 120) -> bool:
    if os.path.isfile(dest) and os.path.getsize(dest) > 0:
        return True
    ensure_parent(dest)
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "ePerturb-fm-v1"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = resp.read()
        with open(dest, "wb") as f:
            f.write(data)
        return os.path.getsize(dest) > 0
    except Exception as exc:
        print(f"download failed {url}: {exc}", flush=True)
        return False


def discover_paths(model: str) -> Dict[str, Optional[str]]:
    """Resolve checkpoint directories under ROOT (and optional HF cache)."""
    out: Dict[str, Optional[str]] = {}
    hf_home = os.environ.get("HF_HOME", os.path.join(ROOT, ".cache/huggingface"))
    candidates = {
        "geneformer": [
            os.path.join(ROOT, "models/geneformer/Geneformer-V1-10M"),
            os.path.join(ROOT, "models/geneformer"),
            os.path.join(ROOT, "repos/eScreen/data/geneformer/Geneformer-V1-10M"),
        ],
        "scgpt": [
            os.path.join(ROOT, "models/scgpt_tdc"),
            os.path.join(ROOT, "models/scgpt_human"),
            os.path.join(hf_home, "hub/models--tdc--scGPT/snapshots"),
        ],
        "scfoundation": [
            os.path.join(ROOT, "models/scfoundation_gene"),
            os.path.join(hf_home, "hub/models--perturblab--scfoundation-gene/snapshots"),
        ],
    }
    for base in candidates.get(model, []):
        if not os.path.isdir(base):
            continue
        if model == "geneformer":
            ckpt = base if os.path.isfile(os.path.join(base, "model.safetensors")) else None
            if ckpt is None and os.path.isdir(os.path.join(base, "Geneformer-V1-10M")):
                ckpt = os.path.join(base, "Geneformer-V1-10M")
            dict_dir = os.path.join(ROOT, "models/geneformer/gene_dictionaries_30m")
            if ckpt and os.path.isfile(os.path.join(ckpt, "model.safetensors")):
                out["checkpoint"] = ckpt
                out["dict_dir"] = dict_dir if os.path.isdir(dict_dir) else None
                break
        elif model == "scgpt":
            if os.path.isfile(os.path.join(base, "model.safetensors")):
                out["checkpoint"] = base
                break
            # HF snapshot layout: pick newest subdir with weights
            if "snapshots" in base:
                subs = sorted(
                    (d for d in os.listdir(base) if os.path.isdir(os.path.join(base, d))),
                    key=lambda x: os.path.getmtime(os.path.join(base, x)),
                    reverse=True,
                )
                for sub in subs:
                    p = os.path.join(base, sub)
                    if os.path.isfile(os.path.join(p, "model.safetensors")):
                        out["checkpoint"] = p
                        break
                if out.get("checkpoint"):
                    break
        elif model == "scfoundation":
            if os.path.isfile(os.path.join(base, "model.pt")):
                out["checkpoint"] = base
                break
            if "snapshots" in base:
                subs = sorted(
                    (d for d in os.listdir(base) if os.path.isdir(os.path.join(base, d))),
                    key=lambda x: os.path.getmtime(os.path.join(base, x)),
                    reverse=True,
                )
                for sub in subs:
                    p = os.path.join(base, sub)
                    if os.path.isfile(os.path.join(p, "model.pt")):
                        out["checkpoint"] = p
                        break
                if out.get("checkpoint"):
                    break
    return out


def subset_universe(
    universe: Dict[str, str],
    max_genes: int,
    seed: int = 20261130,
) -> Dict[str, str]:
    if max_genes <= 0 or max_genes >= len(universe):
        return universe
    rng = np.random.default_rng(seed)
    keys = sorted(universe)
    pick = rng.choice(len(keys), size=max_genes, replace=False)
    pick = sorted(keys[i] for i in pick)
    return {k: universe[k] for k in pick}


def l2_normalize_rows(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return x / norms


def cosine_topk_edges(
    ids: Sequence[str],
    x: np.ndarray,
    topk: int,
    edge_type: str,
    source: str,
) -> List[Tuple]:
    x = l2_normalize_rows(np.asarray(x, dtype=np.float32))
    rows: List[Tuple] = []
    bs = 256
    n = x.shape[0]
    for i in range(0, n, bs):
        sim = x[i : i + bs] @ x.T
        for r in range(sim.shape[0]):
            sim[r, i + r] = -np.inf
        idx = np.argpartition(-sim, min(topk, sim.shape[1] - 1), axis=1)[:, :topk]
        for r in range(sim.shape[0]):
            cols = idx[r]
            order = np.argsort(-sim[r, cols])
            for c in cols[order]:
                rows.append(
                    (
                        ids[i + r],
                        ids[c],
                        0,
                        round(float(sim[r, c]), 6),
                        edge_type,
                        source,
                        0,
                        "cosine_token",
                    )
                )
        print(f"topk {min(i + bs, n)}/{n}", flush=True)
    return rows


def save_npz(path: str, eids: List[str], symbols: List[str], emb: np.ndarray, meta: dict) -> None:
    ensure_parent(path)
    np.savez_compressed(
        path,
        ensembl_id=np.array(eids, dtype=object),
        symbol=np.array(symbols, dtype=object),
        embedding=emb.astype(np.float32),
        meta_json=json.dumps(meta),
    )
    print(f"wrote {path} genes={len(eids)} dim={emb.shape[1]}", flush=True)


def _layernorm_rows(x: np.ndarray, weight: np.ndarray, bias: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    mean = x.mean(axis=1, keepdims=True)
    var = x.var(axis=1, keepdims=True)
    x = (x - mean) / np.sqrt(var + eps)
    return x * weight + bias


@dataclass
class ExtractResult:
    eids: List[str]
    symbols: List[str]
    embeddings: np.ndarray
    mode: str
    qc: dict


# --- §4.6 mode: token embedding (cell-free) ---


def extract_token_geneformer(
    universe: Dict[str, str],
    paths: Dict[str, Optional[str]],
) -> ExtractResult:
    from safetensors.torch import load_file

    ckpt = paths.get("checkpoint")
    dict_dir = paths.get("dict_dir")
    if not ckpt or not dict_dir:
        raise FileNotFoundError("Geneformer checkpoint or gene_dictionaries_30m missing")
    tok = pickle.load(open(os.path.join(dict_dir, "token_dictionary_gc30M.pkl"), "rb"))
    w = load_file(os.path.join(ckpt, "model.safetensors"))["bert.embeddings.word_embeddings.weight"]
    w = w.numpy().astype(np.float32)
    eids, syms, vecs, miss = [], [], [], 0
    for eid, sym in universe.items():
        tid = tok.get(eid)
        if tid is None:
            miss += 1
            continue
        eids.append(eid)
        syms.append(sym)
        vecs.append(w[tid])
    if not vecs:
        raise RuntimeError("no Geneformer token hits in universe")
    emb = np.vstack(vecs)
    qc = {
        "mode": "token",
        "checkpoint": ckpt,
        "dim": int(emb.shape[1]),
        "genes_with_embedding": len(eids),
        "genes_missing_vocab": miss,
    }
    return ExtractResult(eids, syms, emb, "token", qc)


def _load_scgpt_vocab(ckpt_dir: str) -> Dict[str, int]:
    extra = os.path.join(ROOT, "models/scGPT_repo/scgpt/tokenizer/default_gene_vocab.json")
    for path in (
        os.path.join(ckpt_dir, "default_gene_vocab.json"),
        os.path.join(ckpt_dir, "gene_vocab.json"),
        os.path.join(ckpt_dir, "vocab.json"),
        extra,
    ):
        if os.path.isfile(path):
            with open(path) as f:
                return json.load(f)
    dest = os.path.join(ckpt_dir, "gene_vocab.json")
    url = MODEL_DOWNLOADS["scgpt"]["vocab_url"]
    if download_url(url, dest):
        with open(dest) as f:
            return json.load(f)
    raise FileNotFoundError(
        f"scGPT gene vocab not found under {ckpt_dir}; see README download URLs"
    )


def extract_token_scgpt(
    universe: Dict[str, str],
    approved: Dict[str, str],
    extra: Dict[str, str],
    paths: Dict[str, Optional[str]],
) -> ExtractResult:
    from safetensors.torch import load_file

    ckpt = paths.get("checkpoint")
    if not ckpt:
        raise FileNotFoundError("scGPT checkpoint missing (tdc/scGPT or scGPT_human)")
    st = load_file(os.path.join(ckpt, "model.safetensors"))
    w = st["gene_encoder.embedding.weight"].numpy().astype(np.float32)
    gamma = st["gene_encoder.enc_norm.weight"].numpy().astype(np.float32)
    beta = st["gene_encoder.enc_norm.bias"].numpy().astype(np.float32)
    vocab = _load_scgpt_vocab(ckpt)
    eids, syms, vecs, miss = [], [], [], 0
    for eid, sym in universe.items():
        tid = vocab.get(sym) or vocab.get(sym.upper()) or vocab.get(eid)
        if tid is None:
            # try HGNC alias symbols from id map
            for alt in (sym.upper(), sym.lower()):
                tid = vocab.get(alt)
                if tid is not None:
                    break
        if tid is None:
            miss += 1
            continue
        eids.append(eid)
        syms.append(sym)
        vecs.append(w[tid])
    if not vecs:
        raise RuntimeError("no scGPT token hits in universe")
    emb = _layernorm_rows(np.vstack(vecs), gamma, beta)
    qc = {
        "mode": "token",
        "checkpoint": ckpt,
        "vocab_size": len(vocab),
        "dim": int(emb.shape[1]),
        "genes_with_embedding": len(eids),
        "genes_missing_vocab": miss,
        "note": "LayerNorm applied on token rows (GeneEncoder.enc_norm)",
    }
    return ExtractResult(eids, syms, emb, "token", qc)


def _load_scfoundation_genemap(ckpt_dir: str) -> List[Tuple[int, str]]:
    """Return (gene_index, gene_symbol) in model gene order."""
    candidates = [
        os.path.join(ckpt_dir, "OS_scRNA_gene_index.19264.tsv"),
        os.path.join(ckpt_dir, "genemap.tsv"),
        os.path.join(ckpt_dir, "genemap.csv"),
        os.path.join(ROOT, "models/scFoundation_repo/model/OS_scRNA_gene_index.19264.tsv"),
    ]
    path = next((p for p in candidates if os.path.isfile(p)), None)
    if path is None:
        dest = os.path.join(ckpt_dir, "genemap.csv")
        download_url(MODEL_DOWNLOADS["scfoundation"]["genemap_url"], dest)
        path = dest if os.path.isfile(dest) else None
    if path is None:
        raise FileNotFoundError(
            "scFoundation gene index file missing; clone "
            "biomap-research/scFoundation model/OS_scRNA_gene_index.19264.tsv"
        )
    rows: List[Tuple[int, str]] = []
    delim = "\t" if path.endswith(".tsv") else ","
    with open(path, newline="") as f:
        reader = csv.DictReader(f, delimiter=delim)
        fields = {h.lower(): h for h in (reader.fieldnames or [])}
        sym_key = (
            fields.get("gene_symbol")
            or fields.get("gene_name")
            or fields.get("symbol")
            or fields.get("gene")
        )
        idx_key = fields.get("gene_index") or fields.get("index") or fields.get("id")
        if not sym_key or not idx_key:
            f.seek(0)
            for i, line in enumerate(f):
                if i == 0:
                    continue
                parts = line.rstrip("\n").split(delim)
                if len(parts) < 2:
                    continue
                rows.append((int(parts[1]), parts[0]))
            return rows
        for r in reader:
            rows.append((int(r[idx_key]), r[sym_key]))
    return rows


def extract_token_scfoundation(
    universe: Dict[str, str],
    approved: Dict[str, str],
    extra: Dict[str, str],
    paths: Dict[str, Optional[str]],
) -> ExtractResult:
    import torch

    ckpt = paths.get("checkpoint")
    if not ckpt:
        raise FileNotFoundError("scFoundation gene checkpoint missing")
    genemap = _load_scfoundation_genemap(ckpt)
    state = torch.load(os.path.join(ckpt, "model.pt"), map_location="cpu")
    pos = state["pos_emb.weight"].numpy().astype(np.float32)
    sym_to_row: Dict[str, int] = {}
    for idx, sym in genemap:
        sym_to_row.setdefault(sym, idx)
        sym_to_row.setdefault(sym.upper(), idx)
    eids, syms, vecs, miss = [], [], [], 0
    for eid, sym in universe.items():
        row = sym_to_row.get(sym) or sym_to_row.get(sym.upper())
        if row is None:
            miss += 1
            continue
        if row < 0 or row >= pos.shape[0]:
            miss += 1
            continue
        eids.append(eid)
        syms.append(sym)
        vecs.append(pos[row])
    if not vecs:
        raise RuntimeError("no scFoundation token hits in universe (need genemap.csv)")
    emb = np.vstack(vecs)
    qc = {
        "mode": "token",
        "checkpoint": ckpt,
        "dim": int(emb.shape[1]),
        "genes_with_embedding": len(eids),
        "genes_missing_vocab": miss,
        "note": "Uses pos_emb rows indexed by genemap (static gene position table).",
    }
    return ExtractResult(eids, syms, emb, "token", qc)


# --- §4.6 modes requiring K562 control cells (stub / future) ---


def sample_k562_control_cell_indices(max_cells: int, seed: int = 0) -> Tuple[str, np.ndarray, List[str]]:
    """Return (h5ad file, row indices, var ensembl ids) for control K562 cells."""
    rng = np.random.default_rng(seed)
    for fn in K562_FILES:
        path = os.path.join(H5AD, fn)
        if not os.path.isfile(path):
            continue
        with h5py.File(path, "r") as h:
            cats = [decode(x) for x in h["obs"]["perturbation"]["categories"][:]]
            codes = h["obs"]["perturbation"]["codes"][:]
            var_eids = [decode(x) for x in h["var"]["ensembl_id"][:]]
        ctrl_rows = []
        for i, code in enumerate(codes):
            if code < 0:
                continue
            name = cats[code]
            if CTRL_RE.search(name or ""):
                ctrl_rows.append(i)
        if not ctrl_rows:
            continue
        if len(ctrl_rows) > max_cells:
            ctrl_rows = rng.choice(ctrl_rows, size=max_cells, replace=False).tolist()
        return fn, np.array(ctrl_rows, dtype=np.int64), var_eids
    raise RuntimeError("no K562 control cells found in normalized h5ad pool")


def extract_hidden_state_geneformer(*_a, **_kw):
    raise NotImplementedError(
        "Geneformer hidden-state mode needs a forward pass on ranked gene tokens per cell "
        "(transformers forward; env torchvision import is currently broken). "
        "Use --mode token for smoke, or fix torchvision/torch pairing for full run."
    )


def extract_attention_geneformer(*_a, **_kw):
    raise NotImplementedError(
        "Geneformer attention edges need last-layer multi-head attention averaged over "
        "K562 control cells (see proposal §4.6)."
    )


def extract_hidden_state_scgpt(*_a, **_kw):
    raise NotImplementedError(
        "scGPT hidden-state mode: mean last-layer gene hidden states over K562 controls "
        "(requires scGPT full forward, not shipped in this smoke script)."
    )


def extract_attention_scgpt(*_a, **_kw):
    raise NotImplementedError(
        "scGPT attention mode: average last-layer attention on K562 controls (§4.6)."
    )


def extract_hidden_state_scfoundation(*_a, **_kw):
    raise NotImplementedError(
        "scFoundation contextual gene embeddings need predict_embedding on K562 adata "
        "(perturblab / biomap inference code)."
    )


def extract_attention_scfoundation(*_a, **_kw):
    raise NotImplementedError("scFoundation attention edges deferred to full GPU pipeline.")


EXTRACTORS: Dict[str, Dict[str, Callable[..., ExtractResult]]] = {
    "geneformer": {"token": extract_token_geneformer},
    "scgpt": {"token": extract_token_scgpt},
    "scfoundation": {"token": extract_token_scfoundation},
}


SOURCE_TAG = {
    "geneformer": "Geneformer_V1_10M",
    "scgpt": "scGPT_human_tdc",
    "scfoundation": "scFoundation_gene_v1",
}


def run_one_model(
    model: str,
    mode: str,
    universe: Dict[str, str],
    approved,
    extra,
    topk: int,
    max_cells: int,
) -> dict:
    paths = discover_paths(model)
    qc: dict = {"model": model, "modes": {}, "paths_discovered": paths}
    if mode not in ("token", "all"):
        qc["status"] = "skipped"
        qc["error"] = f"mode {mode} not implemented for smoke; only token"
        return qc
    try:
        fn = EXTRACTORS[model]["token"]
        if model == "geneformer":
            res = fn(universe, paths)
        else:
            res = fn(universe, approved, extra, paths)
    except Exception as exc:
        qc["status"] = "error"
        qc["error"] = str(exc)
        qc["download_hints"] = MODEL_DOWNLOADS.get(model, {}).get("urls", [])
        return qc

    tag = SOURCE_TAG[model]
    npz_path = os.path.join(OUT, f"fm_{model}_token_v1.npz")
    meta = {
        "model": model,
        "representation": "token",
        "built_at": utc_now_iso(),
        "n_genes": len(res.eids),
    }
    save_npz(npz_path, res.eids, res.symbols, res.embeddings, meta)

    edges = cosine_topk_edges(
        res.eids,
        res.embeddings,
        topk,
        edge_type="fm_similarity",
        source=tag,
    )
    edge_path = os.path.join(OUT, f"fm_{model}_topk.tsv.gz")
    emit_tf_table(edges, edge_path)

    # record control-cell sampling for future hidden/attn modes
    try:
        fn_h5, rows, _var = sample_k562_control_cell_indices(max_cells)
        qc["k562_control_cells"] = {"file": fn_h5, "n_cells": int(len(rows))}
    except Exception as exc:
        qc["k562_control_cells"] = {"error": str(exc)}

    qc["status"] = "ok"
    qc["modes"]["token"] = res.qc
    qc["modes"]["token"].update(
        {
            "npz": npz_path,
            "edges_tsv": edge_path,
            "n_edges": len(edges),
            "topk": topk,
        }
    )
    return qc


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--model",
        choices=["scgpt", "geneformer", "scfoundation", "all"],
        default="all",
    )
    p.add_argument("--mode", choices=["token", "hidden", "attention", "all"], default="token")
    p.add_argument("--max-cells", type=int, default=512, help="K562 control cells cap (context modes)")
    p.add_argument("--max-genes", type=int, default=512, help="Universe subset for smoke runs (0=all)")
    p.add_argument("--topk", type=int, default=32)
    p.add_argument("--seed", type=int, default=20261130)
    p.add_argument("--out", default=OUT)
    return p.parse_args()


def main():
    args = parse_args()
    global OUT, QC_PATH
    OUT = args.out
    QC_PATH = os.path.join(OUT, "qc_fm_embeddings.json")
    os.makedirs(OUT, exist_ok=True)

    if os.environ.get("HF_ENDPOINT") is None:
        os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

    universe = load_universe()
    approved, extra = load_symbol_map()
    uni = subset_universe(universe, args.max_genes, seed=args.seed)

    models = ["scgpt", "geneformer", "scfoundation"] if args.model == "all" else [args.model]
    qc_root = {
        "built_at": utc_now(),
        "n_universe_full": len(universe),
        "n_universe_run": len(uni),
        "max_cells": args.max_cells,
        "topk": args.topk,
        "mode_requested": args.mode,
        "out_dir": OUT,
        "models": {},
    }

    for m in models:
        print(f"=== {m} ===", flush=True)
        qc_root["models"][m] = run_one_model(
            m, args.mode, uni, approved, extra, args.topk, args.max_cells
        )

    with open(QC_PATH, "w") as f:
        json.dump(qc_root, f, indent=2)
    print("qc", QC_PATH, flush=True)


if __name__ == "__main__":
    main()