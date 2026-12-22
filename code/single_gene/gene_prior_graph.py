#!/usr/bin/env python
"""Multi-channel prior graph loader with Hallmark pathway holdout masking (v2 §4.2, §5)."""

from __future__ import annotations

import csv
import gzip
import glob
import json
import os
from collections import defaultdict
from dataclasses import dataclass
from typing import Callable, Iterable, Iterator, Mapping, Sequence

DEFAULT_CONFIG = "/cluster3/labData/rchen/ePerturb/data/metadata/eval_config_gene_v1.json"
DEFAULT_PRIORS_DIR = "/cluster3/labData/rchen/ePerturb/data/processed/priors/k562_v1"

PATHWAY_MASK_EDGE_TYPES = frozenset({"membership", "pathway_topk"})


@dataclass(frozen=True)
class ChannelSpec:
    channel_id: str
    patterns: tuple[str, ...]
    edge_types: frozenset[str]
    mask_on_pathway_holdout: bool = False
    optional: bool = False
    loader: str = "pairwise"  # pairwise | membership


@dataclass(frozen=True)
class Edge:
    gene_a: str
    gene_b: str
    sign: int
    score: float
    edge_type: str
    source: str
    directed: int
    evidence: str
    channel_id: str


CHANNEL_REGISTRY: dict[str, ChannelSpec] = {
    "pathway_hallmark": ChannelSpec(
        "pathway_hallmark",
        ("pathway_hallmark_*.tsv.gz",),
        frozenset({"membership", "pathway_topk"}),
        mask_on_pathway_holdout=True,
        loader="auto",
    ),
    "pathway_kegg": ChannelSpec(
        "pathway_kegg",
        ("pathway_kegg_*.tsv.gz",),
        frozenset({"membership", "pathway_topk"}),
        mask_on_pathway_holdout=True,
        loader="auto",
    ),
    "pathway_go": ChannelSpec(
        "pathway_go",
        ("pathway_go_bp_*.tsv.gz",),
        frozenset({"membership", "pathway_topk"}),
        mask_on_pathway_holdout=True,
        loader="auto",
    ),
    "pathway_reactome": ChannelSpec(
        "pathway_reactome",
        ("pathway_reactome_*.tsv.gz",),
        frozenset({"membership", "pathway_topk"}),
        mask_on_pathway_holdout=True,
        loader="auto",
    ),
    "tf_collectri": ChannelSpec(
        "tf_collectri",
        ("tf_collectri.tsv.gz",),
        frozenset({"tf_target"}),
    ),
    "tf_signor": ChannelSpec(
        "tf_signor",
        ("tf_signor_transcriptional.tsv.gz",),
        frozenset({"tf_target"}),
    ),
    "tf_dorothea": ChannelSpec(
        "tf_dorothea",
        ("tf_dorothea_AB.tsv.gz",),
        frozenset({"tf_target"}),
    ),
    "tf_trrust": ChannelSpec(
        "tf_trrust",
        ("tf_trrust.tsv.gz",),
        frozenset({"tf_target"}),
    ),
    "tf_chip_k562": ChannelSpec(
        "tf_chip_k562",
        ("chip_k562_atlas_tf_target.tsv.gz",),
        frozenset({"chip_tf_target", "tf_target"}),
        optional=True,
    ),
    "ppi_string": ChannelSpec(
        "ppi_string",
        ("ppi_string_experimental_database.tsv.gz",),
        frozenset({"ppi"}),
    ),
    "lit_extri": ChannelSpec(
        "lit_extri",
        ("literature_extri.tsv.gz",),
        frozenset({"literature", "tf_target"}),
    ),
    "lit_genept": ChannelSpec(
        "lit_genept",
        ("literature_genept_topk.tsv.gz",),
        frozenset({"literature_similarity"}),
    ),
    "fm_geneformer": ChannelSpec(
        "fm_geneformer",
        ("fm_embeddings/gene_v1/fm_geneformer_topk.tsv.gz",),
        frozenset({"fm_similarity"}),
        optional=True,
    ),
    "fm_scgpt": ChannelSpec(
        "fm_scgpt",
        ("fm_embeddings/gene_v1/fm_scgpt_topk.tsv.gz",),
        frozenset({"fm_similarity"}),
        optional=True,
    ),
    "fm_scfoundation": ChannelSpec(
        "fm_scfoundation",
        ("fm_embeddings/gene_v1/fm_scfoundation_topk.tsv.gz",),
        frozenset({"fm_similarity"}),
        optional=True,
    ),
    "grn_ppcor": ChannelSpec(
        "grn_ppcor",
        ("grn_ppcor*.tsv.gz",),
        frozenset({"grn_coexpression"}),
        optional=True,
    ),
    "grn_grnboost2": ChannelSpec(
        "grn_grnboost2",
        ("grn_grnboost2*.tsv.gz",),
        frozenset({"grn_regulatory"}),
        optional=True,
    ),
    "grn_scenic": ChannelSpec(
        "grn_scenic",
        ("grn_scenic*.tsv.gz",),
        frozenset({"grn_regulatory"}),
        optional=True,
    ),
}

PAIRWISE_HEADER = frozenset(
    {"gene_a", "gene_b", "sign", "score", "edge_type", "source", "directed", "evidence"}
)
MEMBERSHIP_HEADER = frozenset(
    {"ensembl_id", "symbol", "geneset_id", "geneset_name", "source", "edge_type", "sign"}
)


def load_eval_config(path: str = DEFAULT_CONFIG) -> dict:
    with open(path) as f:
        return json.load(f)


def _open_tsv(path: str) -> Iterator[dict[str, str]]:
    opener: Callable = open
    if path.endswith(".gz"):
        opener = gzip.open
    with opener(path, "rt", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f, delimiter="\t")
        if not reader.fieldnames:
            return
        for row in reader:
            yield row


def _int_field(val: str, default: int = 0) -> int:
    try:
        return int(float(val))
    except (TypeError, ValueError):
        return default


def _float_field(val: str, default: float = 0.0) -> float:
    try:
        return float(val)
    except (TypeError, ValueError):
        return default


def _parse_pairwise_row(row: dict[str, str], channel_id: str) -> Edge:
    return Edge(
        gene_a=row["gene_a"],
        gene_b=row["gene_b"],
        sign=_int_field(row.get("sign", "0")),
        score=_float_field(row.get("score", "0")),
        edge_type=row.get("edge_type", ""),
        source=row.get("source", ""),
        directed=_int_field(row.get("directed", "0")),
        evidence=row.get("evidence", "") or "",
        channel_id=channel_id,
    )


def _parse_membership_row(row: dict[str, str], channel_id: str) -> Edge:
    gs = row.get("geneset_id") or row.get("geneset_name") or ""
    return Edge(
        gene_a=row["ensembl_id"],
        gene_b=gs,
        sign=_int_field(row.get("sign", "0")),
        score=0.0,
        edge_type=row.get("edge_type", "membership"),
        source=row.get("source", ""),
        directed=0,
        evidence=row.get("geneset_name", gs),
        channel_id=channel_id,
    )


def _infer_loader(path: str, spec: ChannelSpec) -> str:
    if spec.loader != "auto":
        return spec.loader
    basename = os.path.basename(path)
    if "membership" in basename:
        return "membership"
    return "pairwise"


def _load_file(path: str, channel_id: str, spec: ChannelSpec) -> list[Edge]:
    edges: list[Edge] = []
    loader = _infer_loader(path, spec)
    for row in _open_tsv(path):
        if loader == "membership" or MEMBERSHIP_HEADER <= frozenset(row.keys()):
            edges.append(_parse_membership_row(row, channel_id))
        elif PAIRWISE_HEADER <= frozenset(row.keys()):
            edges.append(_parse_pairwise_row(row, channel_id))
    return edges


def load_channels(
    channel_ids: Sequence[str] | None = None,
    priors_dir: str = DEFAULT_PRIORS_DIR,
) -> dict[str, list[Edge]]:
    """Load prior edges grouped by logical channel id."""
    ids = list(channel_ids) if channel_ids is not None else list(CHANNEL_REGISTRY)
    unknown = [c for c in ids if c not in CHANNEL_REGISTRY]
    if unknown:
        raise KeyError(f"Unknown channel id(s): {unknown}")

    out: dict[str, list[Edge]] = {}
    for cid in ids:
        spec = CHANNEL_REGISTRY[cid]
        channel_edges: list[Edge] = []
        matched_any = False
        for pattern in spec.patterns:
            for path in sorted(glob.glob(os.path.join(priors_dir, pattern))):
                matched_any = True
                channel_edges.extend(_load_file(path, cid, spec))
        if not matched_any and not spec.optional:
            raise FileNotFoundError(
                f"Channel {cid}: no files matching {spec.patterns!r} under {priors_dir}"
            )
        out[cid] = channel_edges
    return out


def flatten_edges(channels: Mapping[str, Sequence[Edge]]) -> list[Edge]:
    combined: list[Edge] = []
    for cid in sorted(channels):
        combined.extend(channels[cid])
    return combined


def drop_channels(
    channels: dict[str, list[Edge]],
    channel_ids: Iterable[str],
) -> dict[str, list[Edge]]:
    """Return a copy with listed channels removed (stacking ablation)."""
    drop = set(channel_ids)
    return {k: v for k, v in channels.items() if k not in drop}


def _mask_predicate_from_config(config: dict | None) -> Callable[[Edge], bool]:
    """True if edge should be masked (dropped) under pathway holdout."""
    mask_types = set(PATHWAY_MASK_EDGE_TYPES)
    mask_channels = {
        cid
        for cid, spec in CHANNEL_REGISTRY.items()
        if spec.mask_on_pathway_holdout
    }
    if config:
        ph = config.get("pathway_holdout") or {}
        rule = (ph.get("mask_rule") or "").lower()
        if "go bp" in rule or "go_bp" in rule:
            pass  # covered by pathway_go channel + edge types
        extra_types = ph.get("masked_edge_types")
        if extra_types:
            mask_types.update(extra_types)
        extra_channels = ph.get("masked_channels")
        if extra_channels:
            mask_channels = set(extra_channels)

    def should_mask(edge: Edge) -> bool:
        if edge.edge_type not in mask_types:
            return False
        return edge.channel_id in mask_channels

    return should_mask


def apply_pathway_holdout(
    edges: Sequence[Edge],
    held_out_genes: set[str],
    mask_rule: str | None = None,
    config: dict | None = None,
) -> list[Edge]:
    """
    Drop pathway membership/top-k edges touching any held-out gene endpoint.
    TF, PPI, literature, and ChIP edges are kept unless config extends masking.
    """
    if mask_rule and config is None:
        config = {"pathway_holdout": {"mask_rule": mask_rule}}
    elif mask_rule and config is not None:
        config = {
            **config,
            "pathway_holdout": {
                **(config.get("pathway_holdout") or {}),
                "mask_rule": mask_rule,
            },
        }
    pred = _mask_predicate_from_config(config)
    kept: list[Edge] = []
    for e in edges:
        if not pred(e):
            kept.append(e)
            continue
        if e.gene_a in held_out_genes or e.gene_b in held_out_genes:
            continue
        kept.append(e)
    return kept


def load_hallmark_eligibility_table(path: str) -> list[dict[str, str]]:
    return list(_open_tsv(path))


def hallmark_geneset_names_for_split(
    split_id: str,
    eligibility_path: str,
    eligible_only: bool = True,
) -> list[str]:
    rows = load_hallmark_eligibility_table(eligibility_path)
    names: list[str] = []
    for row in rows:
        if row.get("split") != split_id:
            continue
        if eligible_only and row.get("eligible") not in ("1", "True", "true"):
            continue
        names.append(row["geneset"])
    return names


def load_hallmark_genes_by_geneset(
    priors_dir: str = DEFAULT_PRIORS_DIR,
) -> dict[str, set[str]]:
    pattern = os.path.join(priors_dir, "pathway_hallmark_membership.tsv.gz")
    paths = glob.glob(pattern)
    if not paths:
        raise FileNotFoundError(f"Missing hallmark membership under {priors_dir}")
    by_set: dict[str, set[str]] = defaultdict(set)
    for row in _open_tsv(paths[0]):
        key = row.get("geneset_name") or row.get("geneset_id") or ""
        by_set[key].add(row["ensembl_id"])
    return dict(by_set)


def load_hallmark_held_out_genes(
    split_id: str,
    *,
    hallmark_geneset: str | None = None,
    gene_ids: set[str] | None = None,
    union_all_hallmark: bool = False,
    config_path: str = DEFAULT_CONFIG,
    priors_dir: str = DEFAULT_PRIORS_DIR,
    require_eligible: bool = True,
) -> set[str]:
    """
    Genes held out for a Hallmark pathway holdout evaluation.

    - ``gene_ids``: explicit held-out Ensembl ids (bypasses pathway membership).
    - ``hallmark_geneset``: all universe genes in one Hallmark set (by name).
    - ``union_all_hallmark``: union of every Hallmark membership gene.
    """
    if gene_ids is not None:
        return set(gene_ids)

    cfg = load_eval_config(config_path)
    elig_path = (cfg.get("pathway_holdout") or {}).get("eligibility_table")
    if elig_path and hallmark_geneset and require_eligible:
        ok = False
        for row in load_hallmark_eligibility_table(elig_path):
            if row.get("split") == split_id and row.get("geneset") == hallmark_geneset:
                ok = row.get("eligible") in ("1", "True", "true")
                break
        if not ok:
            raise ValueError(
                f"Geneset {hallmark_geneset!r} not eligible for split {split_id!r}"
            )

    by_set = load_hallmark_genes_by_geneset(priors_dir)
    if union_all_hallmark:
        out: set[str] = set()
        for genes in by_set.values():
            out |= genes
        return out
    if hallmark_geneset is None:
        raise ValueError("Provide hallmark_geneset, gene_ids, or union_all_hallmark=True")
    if hallmark_geneset not in by_set:
        raise KeyError(f"Unknown Hallmark geneset: {hallmark_geneset!r}")
    return set(by_set[hallmark_geneset])


def apply_pathway_holdout_channels(
    channels: dict[str, list[Edge]],
    held_out_genes: set[str],
    **kwargs,
) -> dict[str, list[Edge]]:
    flat = flatten_edges(channels)
    masked = apply_pathway_holdout(flat, held_out_genes, **kwargs)
    by_ch: dict[str, list[Edge]] = defaultdict(list)
    for e in masked:
        by_ch[e.channel_id].append(e)
    return {k: by_ch.get(k, []) for k in channels}


def _self_check() -> list[str]:
    errors: list[str] = []
    if len(CHANNEL_REGISTRY) < 12:
        errors.append("CHANNEL_REGISTRY too small")
    for cid, spec in CHANNEL_REGISTRY.items():
        if not spec.patterns:
            errors.append(f"{cid}: empty patterns")

    demo_set = "TNF-alpha Signaling via NF-kB"
    try:
        held = load_hallmark_held_out_genes(
            "adamson2016", hallmark_geneset=demo_set, require_eligible=True
        )
    except Exception as exc:  # noqa: BLE001
        errors.append(f"hallmark held-out load failed: {exc}")
    else:
        if len(held) < 10:
            errors.append(f"hallmark set too small: {len(held)}")

    try:
        ch = load_channels(
            ["pathway_hallmark", "tf_collectri", "ppi_string"],
            priors_dir=DEFAULT_PRIORS_DIR,
        )
    except Exception as exc:  # noqa: BLE001
        errors.append(f"load_channels failed: {exc}")
        return errors

    flat = flatten_edges(ch)
    if not flat:
        errors.append("no edges loaded in self-check subset")
        return errors

    masked = apply_pathway_holdout(flat, held)
    n_path = sum(1 for e in flat if e.edge_type in PATHWAY_MASK_EDGE_TYPES)
    n_path_after = sum(1 for e in masked if e.edge_type in PATHWAY_MASK_EDGE_TYPES)
    if n_path_after >= n_path:
        errors.append("pathway holdout did not reduce pathway edge count")
    n_tf = sum(1 for e in flat if e.channel_id == "tf_collectri")
    n_tf_after = sum(1 for e in masked if e.channel_id == "tf_collectri")
    if n_tf != n_tf_after:
        errors.append("TF edges changed under pathway holdout")

    dropped = drop_channels(ch, ["ppi_string"])
    if "ppi_string" in dropped:
        errors.append("drop_channels did not remove ppi_string")
    return errors


def main() -> None:
    cfg = load_eval_config()
    mask_rule = (cfg.get("pathway_holdout") or {}).get("mask_rule", "")
    channels = load_channels(priors_dir=DEFAULT_PRIORS_DIR)
    print("edge counts per channel (priors loaded):")
    for cid in sorted(channels):
        print(f"  {cid}: {len(channels[cid])}")

    example_gs = "TNF-alpha Signaling via NF-kB"
    held = load_hallmark_held_out_genes(
        "adamson2016", hallmark_geneset=example_gs, require_eligible=True
    )
    print(f"\nholdout split=adamson2016 hallmark={example_gs!r} n_held_out_genes={len(held)}")

    masked_ch = apply_pathway_holdout_channels(
        channels, held, mask_rule=mask_rule, config=cfg
    )
    print("\nedge counts after pathway holdout masking:")
    for cid in sorted(masked_ch):
        before = len(channels[cid])
        after = len(masked_ch[cid])
        print(f"  {cid}: {after} (was {before})")

    errs = _self_check()
    if errs:
        print("\nSELF-CHECK FAILED:")
        for e in errs:
            print(f"  - {e}")
        raise SystemExit(1)
    print("\nSELF-CHECK OK")


if __name__ == "__main__":
    main()