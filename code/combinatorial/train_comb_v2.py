import argparse
import csv
import json
import pathlib
import pickle
import random
import time
import warnings

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import minimize

warnings.filterwarnings("ignore")

R = pathlib.Path("/cluster2/huanglab/hluo/PerturbMAGE/gene_supplement")
S = pathlib.Path("/cluster3/labData/rchen/ePerturb")
OUT_ROOT = R / "comb_v2"

GENE_ALIASES = {
    "SARS": "SARS1", "DARS": "DARS1", "QARS": "QARS1", "TARS": "TARS1",
    "HARS": "HARS1", "CARS": "CARS1", "SRPR": "SRPRA", "MARS": "MARS1",
    "AARS": "AARS1", "SLMO2": "PRELID3B",
}


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_data_and_priors():
    q = np.load(R / "data/condition_means.npz")
    cond = q["conditions"].astype(str)
    genes = q["gene_names"].astype(str)
    mean_logrna = q["mean_logrna"].astype(np.float64)
    ci = {c: i for i, c in enumerate(cond)}
    gi = {g: i for i, g in enumerate(genes)}
    ctrl = mean_logrna[ci["ctrl"]].copy()
    Y_all = mean_logrna - ctrl  # (237, 4673); only train/val rows ever used in fitting!

    z = np.load(R / "data/priors.npz")
    K_raw = z["kernels"].astype(np.float64)  # (24, 237, 237)
    channels = z["channels"].astype(str).tolist()
    assert np.array_equal(z["conditions"].astype(str), cond)

    # Load GenePT embeddings (unsupervised text priors)
    raw_emb = pd.DataFrame(
        pickle.load(open(S / "data/raw/priors/GenePT_gene_embedding_ada_text.pickle", "rb"))
    ).T
    for old, new in GENE_ALIASES.items():
        if old not in raw_emb.index and new in raw_emb.index:
            raw_emb.loc[old] = raw_emb.loc[new]

    all_pg = sorted(set(g for c in cond if c != "ctrl" for g in c.split("_")))
    gp_dim = raw_emb.shape[1]
    gp_mat = np.zeros((len(all_pg), gp_dim), dtype=np.float64)
    gp_avail = np.zeros(len(all_pg), dtype=bool)
    pg_idx = {g: i for i, g in enumerate(all_pg)}
    for g, i in pg_idx.items():
        if g in raw_emb.index:
            v = raw_emb.loc[g].to_numpy(dtype=np.float64)
            nrm = np.linalg.norm(v)
            if nrm > 1e-12:
                gp_mat[i] = v / nrm
                gp_avail[i] = True

    # Build single-gene similarity tensor: 24 prior channels + GenePT cosine = 25 channels
    sing_cond_idx = np.array([ci[g] for g in all_pg])
    K_sing = np.zeros((len(channels) + 1, len(all_pg), len(all_pg)), dtype=np.float64)
    K_sing[: len(channels)] = K_raw[:, sing_cond_idx, :][:, :, sing_cond_idx]
    gp_cos = gp_mat @ gp_mat.T
    np.fill_diagonal(gp_cos, 0.0)
    K_sing[-1] = gp_cos
    ch_names = channels + ["genept_cos_direct"]

    # Zero out self-diagonal on all single-gene prior channels
    for ch in range(K_sing.shape[0]):
        np.fill_diagonal(K_sing[ch], 0.0)

    # Build unsupervised 24-channel prior SVD embedding for single genes (no expression data used)
    # Concatenate normalized positive kernel rows across the 24 channels, take SVD.
    blocks = []
    for ch in range(len(channels)):
        m = np.maximum(K_sing[ch], 0.0).copy()
        rs = np.linalg.norm(m, axis=1, keepdims=True)
        rs[rs < 1e-12] = 1.0
        blocks.append(m / rs)
    M_prior = np.hstack(blocks)  # (105, 24*105)
    U, svals, _ = np.linalg.svd(M_prior, full_matrices=False)
    k_svd = min(64, len(svals))
    svd_emb = U[:, :k_svd] * np.sqrt(np.maximum(svals[:k_svd], 0.0))
    snrm = np.linalg.norm(svd_emb, axis=1, keepdims=True)
    snrm[snrm < 1e-12] = 1.0
    svd_emb = svd_emb / snrm

    return dict(
        cond=cond, genes=genes, ci=ci, gi=gi, ctrl=ctrl, Y_all=Y_all,
        all_pg=all_pg, pg_idx=pg_idx, sing_cond_idx=sing_cond_idx,
        K_sing=K_sing, ch_names=ch_names,
        gp_mat=gp_mat, gp_avail=gp_avail, svd_emb=svd_emb,
    )


def de20_panel(c_name: str, y: np.ndarray, gi: dict) -> np.ndarray:
    skip = {gi[g] for g in c_name.split("_") if g in gi}
    return np.array([j for j in np.argsort(-np.abs(y), kind="stable")[:20] if j not in skip], dtype=int)


def eval_metrics(c_name: str, pred: np.ndarray, y: np.ndarray, gi: dict) -> dict:
    ix = de20_panel(c_name, y, gi)
    true_set = set(ix.tolist())
    pred_set = set(de20_panel(c_name, pred, gi).tolist())
    mse = float(np.mean((pred[ix] - y[ix]) ** 2))
    denom = float(max(np.mean(y[ix] ** 2), 1e-12))
    nmse = mse / denom

    def corr(a, b):
        if np.std(a) > 1e-12 and np.std(b) > 1e-12:
            return float(np.corrcoef(a, b)[0, 1])
        return float("nan")

    return dict(
        nMSE=nmse,
        MSE=mse,
        pearson=corr(pred, y),
        de20_pearson=corr(pred[ix], y[ix]),
        jaccard=len(pred_set & true_set) / max(len(pred_set | true_set), 1),
    )


# ---------------------------------------------------------------------------
# Branch 1: Agent-Comb (Compositional Multi-Channel Biological Prior Retrieval)
# ---------------------------------------------------------------------------
def _retrieve_single_features(K_sing, Y_sing_lib, query_pg_ids, lib_pg_ids, topk=16, shrink_frac=1.0, fallback_scale=1.0):
    """
    Confidence-gated multi-channel retrieval for query genes from library singles.
    Returns list of arrays of shape (n_ch + 1, n_genes), where row 0 is library mean * fallback_scale.
    When composing double perturbations, fallback_scale=0.5 prevents double-counting the shared mean.
    """
    n_ch = K_sing.shape[0]
    n_lib = len(lib_pg_ids)
    mu = Y_sing_lib.mean(axis=0)  # (G,)
    fb = fallback_scale * mu

    # Precompute median positive similarity mass per channel on the library (unsupervised confidence scale)
    tau = np.zeros(n_ch, dtype=np.float64)
    for ch in range(n_ch):
        sub = np.maximum(K_sing[ch][np.ix_(lib_pg_ids, lib_pg_ids)], 0.0)
        np.fill_diagonal(sub, 0.0)
        row_mass = sub.sum(axis=1)
        pos = row_mass[row_mass > 1e-12]
        tau[ch] = shrink_frac * float(np.median(pos)) if len(pos) > 0 else 1.0

    feats = []
    for q in query_pg_ids:
        sim = np.maximum(K_sing[:, q, lib_pg_ids], 0.0).copy()  # (n_ch, n_lib)
        # Never retrieve self if q happens to be in lib
        for j, lg in enumerate(lib_pg_ids):
            if lg == q:
                sim[:, j] = 0.0
        if n_lib > topk:
            top_idx = np.argpartition(sim, -topk, axis=1)[:, -topk:]
            mask = np.zeros_like(sim, dtype=bool)
            np.put_along_axis(mask, top_idx, True, axis=1)
            sim[~mask] = 0.0

        mass = sim.sum(axis=1)  # (n_ch,)
        w = sim ** 2
        den = w.sum(axis=1)
        wn = np.divide(w, den[:, None], out=np.zeros_like(w), where=den[:, None] > 1e-12)
        p_raw = wn @ Y_sing_lib  # (n_ch, G)
        gate = np.divide(mass, mass + tau, out=np.zeros_like(mass), where=(mass + tau) > 1e-12)
        p_gated = gate[:, None] * p_raw + (1.0 - gate[:, None]) * fb[None, :]
        feats.append(np.vstack([fb[None, :], p_gated]))
    return feats


def _fit_channel_weights(K_sing, pg_ids, Y_sing, gene_names, gi, seed=0):
    """Fit non-negative convex weights across (mean + 25 channels) on single genes via 5-fold CV."""
    n = len(pg_ids)
    n_ch = K_sing.shape[0]
    m = n_ch + 1
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    n_folds = min(5, max(2, n // 10))
    folds = np.array_split(perm, n_folds)

    H = np.zeros((m, m), dtype=np.float64)
    f = np.zeros(m, dtype=np.float64)
    count = 0
    for val_pos in folds:
        val_mask = np.zeros(n, dtype=bool)
        val_mask[val_pos] = True
        tr_pos = np.flatnonzero(~val_mask)
        if len(tr_pos) < 5 or len(val_pos) == 0:
            continue
        lib_pg = pg_ids[tr_pos]
        q_pg = pg_ids[val_pos]
        raw_preds = _retrieve_single_features(K_sing, Y_sing[tr_pos], q_pg, lib_pg)
        for p_mat, vp in zip(raw_preds, val_pos):
            y = Y_sing[vp]
            ix = de20_panel(gene_names[vp], y, gi)
            px = p_mat[:, ix]
            yx = y[ix]
            wt = 1.0 / (len(ix) * max(float(np.mean(yx * yx)), 1e-12))
            H += wt * (px @ px.T)
            f += wt * (px @ yx)
            count += 1

    if count == 0:
        w = np.zeros(m, dtype=np.float64)
        w[0] = 1.0
        return w

    H /= count
    f /= count
    ref = np.zeros(m, dtype=np.float64)
    ref[0] = 1.0
    reg = 5e-2
    res = minimize(
        lambda w: w @ H @ w - 2.0 * f @ w + reg * np.sum((w - ref) ** 2),
        ref,
        jac=lambda w: 2.0 * H @ w - 2.0 * f + 2.0 * reg * (w - ref),
        bounds=[(0.0, 1.0)] * m,
        constraints={"type": "eq", "fun": lambda w: w.sum() - 1.0, "jac": lambda w: np.ones(m)},
        method="SLSQP",
        options={"maxiter": 500, "ftol": 1e-10},
    )
    cw = np.clip(res.x, 0.0, 1.0)
    cw /= max(cw.sum(), 1e-12)
    return cw


def _phi_basis(a: np.ndarray, b: np.ndarray):
    """
    Strictly bounded (Lipschitz-1), symmetric nonlinear composition basis:
      d_dom: larger-magnitude effect at each gene
      d_min: smaller-magnitude effect at each gene
      u_sat: same-sign overlap (captures pathway saturation when < 0)
      u_ant: opposite-sign minor (captures antagonism)
    Note: d_dom + d_min == a + b identically.
    """
    dom_a = np.abs(a) >= np.abs(b)
    d_dom = np.where(dom_a, a, b)
    d_min = np.where(dom_a, b, a)
    same = (a * b) > 0
    opp = (a * b) < 0
    m = np.minimum(np.abs(a), np.abs(b))
    u_sat = np.where(same, np.sign(a) * m, 0.0)
    u_ant = np.where(opp, np.sign(a + b) * m, 0.0)
    return np.stack([d_dom, d_min, u_sat, u_ant], axis=0)  # (4, G)


def _fit_phi_coeffs(a_list, b_list, y_list, c_names, gi, lam=5.0):
    """Fit bounded symmetric operator coefficients c in R^4 shrunk toward additive (1,1,0,0)."""
    ref = np.array([1.0, 1.0, 0.0, 0.0], dtype=np.float64)
    if len(y_list) == 0:
        return ref
    H = np.zeros((4, 4), dtype=np.float64)
    f = np.zeros(4, dtype=np.float64)
    for a, b, y, cn in zip(a_list, b_list, y_list, c_names):
        ix = de20_panel(cn, y, gi)
        B = _phi_basis(a[ix], b[ix])  # (4, |ix|)
        yx = y[ix]
        wt = 1.0 / (len(ix) * max(float(np.mean(yx * yx)), 1e-12))
        H += wt * (B @ B.T)
        f += wt * (B @ yx)
    n = len(y_list)
    H /= n
    f /= n
    A = H + (lam / max(n, 1)) * np.eye(4)
    rhs = f + (lam / max(n, 1)) * ref
    c = np.linalg.solve(A, rhs)
    # Keep coefficients strictly bounded for numerical stability on 2/2 unseen
    c[0] = float(np.clip(c[0], 0.3, 1.5))
    c[1] = float(np.clip(c[1], 0.0, 1.5))
    c[2] = float(np.clip(c[2], -0.8, 0.5))
    c[3] = float(np.clip(c[3], -0.8, 0.5))
    return c


def _apply_phi(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    B = _phi_basis(a, b)
    return np.tensordot(c, B, axes=(0, 0))


def fit_agent_comb(data, tr_idx, Y_tr, seed=0):
    """
    Fit Compositional Agent (Agent-Comb) strictly on training indices tr_idx.
    """
    cond = data["cond"]
    gi = data["gi"]
    pg_idx = data["pg_idx"]
    K_sing = data["K_sing"]

    tr_conds = [cond[i] for i in tr_idx]
    tr_sing_pos = [k for k, c in enumerate(tr_conds) if "_" not in c]
    tr_dbl_pos = [k for k, c in enumerate(tr_conds) if "_" in c]

    seen_genes = [tr_conds[k] for k in tr_sing_pos]
    seen_gi = {g: j for j, g in enumerate(seen_genes)}
    seen_pg_ids = np.array([pg_idx[g] for g in seen_genes], dtype=int)
    Y_sing = Y_tr[tr_sing_pos]  # (n_seen, G)

    # 1. Fit gene-level combinatorial potency s_g and regularized residual delta_g for seen genes
    n_seen = len(seen_genes)
    G = Y_sing.shape[1]
    s_vec = np.ones(n_seen, dtype=np.float64)
    delta_mat = np.zeros((n_seen, G), dtype=np.float64)

    # Collect training doubles where BOTH genes are seen singles
    dbl_pairs = []
    dbl_Y = []
    dbl_names = []
    for k in tr_dbl_pos:
        c = tr_conds[k]
        g1, g2 = c.split("_")
        if g1 in seen_gi and g2 in seen_gi:
            dbl_pairs.append((seen_gi[g1], seen_gi[g2]))
            dbl_Y.append(Y_tr[k])
            dbl_names.append(c)

    if len(dbl_pairs) >= 5:
        dbl_Y_arr = np.stack(dbl_Y, axis=0)  # (nd, G)
        nd = len(dbl_pairs)
        lam_s = 1.0
        lam_d = 4.0

        # Alternating ridge least squares (3 passes): Y_{AB} ~ s_A Y_A + s_B Y_B + delta_A + delta_B
        # Build incidence matrix D (nd, n_seen)
        D = np.zeros((nd, n_seen), dtype=np.float64)
        for r, (i1, i2) in enumerate(dbl_pairs):
            D[r, i1] += 1.0
            D[r, i2] += 1.0

        # Precompute weighted solve matrix for delta_mat
        A_d = D.T @ D + lam_d * np.eye(n_seen)

        for _ in range(3):
            # Step A: fit scalar potency s_g per gene holding delta fixed (anchored at 1.0)
            target = dbl_Y_arr - D @ delta_mat
            H_s = np.zeros((n_seen, n_seen), dtype=np.float64)
            f_s = np.zeros(n_seen, dtype=np.float64)
            for r, (i1, i2) in enumerate(dbl_pairs):
                y_ab = target[r]
                ix = de20_panel(dbl_names[r], dbl_Y_arr[r], gi)
                v1 = Y_sing[i1, ix]
                v2 = Y_sing[i2, ix]
                yt = y_ab[ix]
                wt = 1.0 / (len(ix) * max(float(np.mean(dbl_Y_arr[r, ix] ** 2)), 1e-12))
                H_s[i1, i1] += wt * float(v1 @ v1)
                H_s[i2, i2] += wt * float(v2 @ v2)
                H_s[i1, i2] += wt * float(v1 @ v2)
                H_s[i2, i1] += wt * float(v2 @ v1)
                f_s[i1] += wt * float(v1 @ yt)
                f_s[i2] += wt * float(v2 @ yt)
            s_vec = np.linalg.solve(H_s + lam_s * np.eye(n_seen), f_s + lam_s * np.ones(n_seen))
            s_vec = np.clip(s_vec, 0.5, 1.4)

            # Step B: fit regularized gene-level residual delta_g holding s_g fixed
            pred_s = np.stack([s_vec[i1] * Y_sing[i1] + s_vec[i2] * Y_sing[i2] for i1, i2 in dbl_pairs], axis=0)
            R_mat = dbl_Y_arr - pred_s
            delta_mat = np.linalg.solve(A_d, D.T @ R_mat)

    Y_seen_eff = s_vec[:, None] * Y_sing + delta_mat

    # 2. Fit confidence-gated multi-channel weights for unseen single-gene retrieval
    cw = _fit_channel_weights(K_sing, seen_pg_ids, Y_sing, seen_genes, gi, seed=seed)

    # 3. Fit bounded symmetric saturation operator Phi on training doubles
    if len(dbl_pairs) >= 5:
        a_list = [Y_seen_eff[i1] for i1, i2 in dbl_pairs]
        b_list = [Y_seen_eff[i2] for i1, i2 in dbl_pairs]
        phi_c = _fit_phi_coeffs(a_list, b_list, dbl_Y, dbl_names, gi, lam=2.0)
    else:
        phi_c = np.array([1.0, 1.0, 0.0, 0.0], dtype=np.float64)

    return dict(
        seen_genes=seen_genes,
        seen_gi=seen_gi,
        seen_pg_ids=seen_pg_ids,
        Y_sing=Y_sing,
        Y_seen_eff=Y_seen_eff,
        s_vec=s_vec,
        delta_mat=delta_mat,
        cw=cw,
        phi_c=phi_c,
    )


def predict_agent_comb(model, data, query_conds):
    """Predict condition deltas using fitted Agent-Comb model."""
    K_sing = data["K_sing"]
    pg_idx = data["pg_idx"]
    seen_gi = model["seen_gi"]
    seen_pg_ids = model["seen_pg_ids"]
    Y_sing = model["Y_sing"]
    Y_seen_eff = model["Y_seen_eff"]
    cw = model["cw"]
    phi_c = model["phi_c"]

    # Cache single-gene retrieval predictions for any unseen gene appearing in query_conds
    needed_unseen = sorted(
        set(g for c in query_conds if c != "ctrl" for g in c.split("_") if g not in seen_gi)
    )
    unseen_pred_sing = {}
    unseen_pred_dbl = {}
    if needed_unseen:
        q_pg_ids = np.array([pg_idx[g] for g in needed_unseen], dtype=int)
        raw_sing = _retrieve_single_features(K_sing, Y_sing, q_pg_ids, seen_pg_ids, fallback_scale=1.0)
        raw_dbl = _retrieve_single_features(K_sing, Y_sing, q_pg_ids, seen_pg_ids, fallback_scale=0.5)
        for g, fs, fd in zip(needed_unseen, raw_sing, raw_dbl):
            unseen_pred_sing[g] = cw @ fs  # (G,)
            unseen_pred_dbl[g] = cw @ fd   # (G,)

    preds = []
    for c in query_conds:
        if c == "ctrl":
            preds.append(np.zeros(Y_sing.shape[1], dtype=np.float64))
        elif "_" not in c:
            preds.append(Y_sing[seen_gi[c]] if c in seen_gi else unseen_pred_sing[c])
        else:
            g1, g2 = c.split("_")
            # Use calibrated single effect when seen, half-mean fallback retrieval when unseen
            a = Y_seen_eff[seen_gi[g1]] if g1 in seen_gi else unseen_pred_dbl[g1]
            b = Y_seen_eff[seen_gi[g2]] if g2 in seen_gi else unseen_pred_dbl[g2]
            preds.append(_apply_phi(a, b, phi_c))
    return np.stack(preds, axis=0)


# ---------------------------------------------------------------------------
# Branch 2: Post-MPN (Scouter-inspired Multi-Prior Nonlinear Residual MLP)
# ---------------------------------------------------------------------------
def build_condition_embeddings(data, cond_names, w_gp=1.0, w_svd=0.35):
    pg_idx = data["pg_idx"]
    gp_mat = data["gp_mat"]
    svd_emb = data["svd_emb"]
    gene_emb = np.hstack([w_gp * gp_mat, w_svd * svd_emb])  # (105, 1536 + 64)
    out = np.zeros((len(cond_names), gene_emb.shape[1]), dtype=np.float32)
    for r, c in enumerate(cond_names):
        if c == "ctrl":
            continue
        vec = np.zeros(gene_emb.shape[1], dtype=np.float64)
        for g in c.split("_"):
            if g in pg_idx:
                vec += gene_emb[pg_idx[g]]
        out[r] = vec.astype(np.float32)
    return out


class ResBlockSELU(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.15):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, dim),
            nn.SELU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
        )
        self.act = nn.SELU()

    def forward(self, x):
        return self.act(x + self.net(x))


class PostMPN(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, hidden: int = 512, n_blocks: int = 2, dropout: float = 0.15):
        super().__init__()
        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.SELU(),
            nn.Dropout(dropout),
        )
        self.blocks = nn.ModuleList([ResBlockSELU(hidden, dropout) for _ in range(n_blocks)])
        self.head = nn.Linear(hidden, out_dim)

    def forward(self, x):
        h = self.in_proj(x)
        for blk in self.blocks:
            h = blk(h)
        return self.head(h)


def _de20_loss_batch(pred: torch.Tensor, target: torch.Tensor, masks: torch.Tensor, denoms: torch.Tensor):
    """Condition-level full-gene MSE + gentle cosine direction alignment (prevents DE20 amplitude inflation)."""
    mse_all = F.mse_loss(pred, target)
    t_norm = torch.norm(target, dim=1)
    valid = t_norm > 1e-6
    if valid.any():
        cos = 1.0 - F.cosine_similarity(pred[valid], target[valid], dim=1).mean()
    else:
        cos = torch.tensor(0.0, device=pred.device)
    return mse_all + 0.002 * cos


def _precompute_de20_tensors(cond_names, Y_arr, gi, device):
    n, g = Y_arr.shape
    masks = np.zeros((n, g), dtype=np.float32)
    denoms = np.ones(n, dtype=np.float32)
    for i, c in enumerate(cond_names):
        if c == "ctrl":
            continue
        ix = de20_panel(c, Y_arr[i], gi)
        if len(ix) > 0:
            masks[i, ix] = 1.0
            denoms[i] = float(max(np.mean(Y_arr[i, ix] ** 2), 1e-6))
    return (
        torch.tensor(masks, device=device),
        torch.tensor(denoms, device=device),
    )


def fit_post_mpn(
    X_tr, Y_tr, cond_tr, X_va, Y_va, cond_va, gi, device,
    seed=1, hidden=512, n_blocks=2, dropout=0.20, lr=1e-3, wd=2e-2,
    epochs=260, patience=45, input_noise=0.02,
):
    set_seed(seed)
    in_dim = X_tr.shape[1]
    out_dim = Y_tr.shape[1]

    # Add explicit ctrl -> 0 anchor row
    X_tr_a = np.vstack([X_tr, np.zeros((1, in_dim), dtype=np.float32)])
    Y_tr_a = np.vstack([Y_tr, np.zeros((1, out_dim), dtype=np.float32)])
    c_tr_a = list(cond_tr) + ["ctrl"]

    xt = torch.tensor(X_tr_a, dtype=torch.float32, device=device)
    yt = torch.tensor(Y_tr_a, dtype=torch.float32, device=device)
    mt, dt = _precompute_de20_tensors(c_tr_a, Y_tr_a, gi, device)

    has_val = X_va is not None and len(X_va) > 0
    if has_val:
        xv = torch.tensor(X_va, dtype=torch.float32, device=device)
        yv = torch.tensor(Y_va, dtype=torch.float32, device=device)
        mv, dv = _precompute_de20_tensors(cond_va, Y_va, gi, device)

    model = PostMPN(in_dim, out_dim, hidden=hidden, n_blocks=n_blocks, dropout=dropout).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.05)

    best_score = float("inf")
    best_state = None
    best_epoch = 0
    bad = 0

    for ep in range(1, epochs + 1):
        model.train()
        opt.zero_grad()
        xin = xt + input_noise * torch.randn_like(xt) if input_noise > 0 else xt
        pred = model(xin)
        loss = _de20_loss_batch(pred, yt, mt, dt)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        sched.step()

        if has_val:
            model.eval()
            with torch.no_grad():
                pv = model(xv)
                diff_sq = (pv - yv) ** 2
                de_mse = (diff_sq * mv).sum(dim=1) / torch.clamp(mv.sum(dim=1), min=1.0)
                score = float((de_mse / dv).mean().item())
            if score < best_score - 1e-5:
                best_score = score
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                best_epoch = ep
                bad = 0
            else:
                bad += 1
                if bad >= patience:
                    break
        else:
            best_epoch = ep

    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    model.eval()
    return model, dict(best_val_nmse=best_score if has_val else None, best_epoch=best_epoch)


def predict_post_mpn(model, X, device):
    model.eval()
    with torch.no_grad():
        xt = torch.tensor(X, dtype=torch.float32, device=device)
        return model(xt).cpu().numpy().astype(np.float64)


# ---------------------------------------------------------------------------
# Branch 3: Full Fusion (Ternary Simplex Gene-Grouped OOF Fusion)
# ---------------------------------------------------------------------------
def fit_ternary_simplex(pred_a, pred_p, Y_true, cond_names, gi, prior_w=(0.5, 0.5), reg=1e-3):
    """
    Solve min_{w1>=0, w2>=0, w1+w2<=1} mean_i nMSE_DE20(w1*a_i + w2*p_i, y_i) + reg*||w - prior_w||^2.
    """
    if len(Y_true) == 0:
        return float(prior_w[0]), float(prior_w[1])

    H = np.zeros((2, 2), dtype=np.float64)
    f = np.zeros(2, dtype=np.float64)
    for a, p, y, cn in zip(pred_a, pred_p, Y_true, cond_names):
        ix = de20_panel(cn, y, gi)
        yx = y[ix]
        wt = 1.0 / (len(ix) * max(float(np.mean(yx * yx)), 1e-12))
        M = np.stack([a[ix], p[ix]], axis=0)  # (2, |ix|)
        H += wt * (M @ M.T)
        f += wt * (M @ yx)
    n = len(Y_true)
    H /= n
    f /= n
    pw = np.array(prior_w, dtype=np.float64)

    def obj(w):
        return float(w @ H @ w - 2.0 * f @ w + reg * np.sum((w - pw) ** 2))

    def jac(w):
        return 2.0 * H @ w - 2.0 * f + 2.0 * reg * (w - pw)

    res = minimize(
        obj, pw, jac=jac,
        bounds=[(0.0, 1.0), (0.0, 1.0)],
        constraints={"type": "ineq", "fun": lambda w: 1.0 - w[0] - w[1], "jac": lambda w: np.array([-1.0, -1.0])},
        method="SLSQP",
        options={"maxiter": 300, "ftol": 1e-10},
    )
    w = np.clip(res.x, 0.0, 1.0)
    if w.sum() > 1.0:
        w /= w.sum()
    return float(w[0]), float(w[1])


def make_gene_grouped_oof_folds(cond_tr, seed=0, n_folds=4):
    """
    Partition training single genes into n_folds disjoint groups.
    For each fold k, held-out genes = G_k.
    - inner train = all conditions containing NO gene from G_k (so G_k are genuinely unseen!)
    - inner eval doubles = doubles containing 1 or 2 genes from G_k (exact 1/2 and 2/2 simulation!)
    """
    sing_genes = sorted(set(c for c in cond_tr if "_" not in c))
    rng = np.random.default_rng(seed)
    perm = rng.permutation(sing_genes)
    gene_folds = [set(g.tolist()) for g in np.array_split(perm, n_folds)]

    folds = []
    for k, held_g in enumerate(gene_folds):
        fit_pos = []
        ev1_pos = []
        ev2_pos = []
        ev0_pos = []
        for pos, c in enumerate(cond_tr):
            gs = c.split("_")
            u = sum(g in held_g for g in gs)
            if u == 0:
                fit_pos.append(pos)
                if "_" in c:
                    ev0_pos.append(pos)
            elif "_" in c and u == 1:
                ev1_pos.append(pos)
            elif "_" in c and u == 2:
                ev2_pos.append(pos)
        folds.append(dict(
            held_g=held_g,
            fit_pos=np.array(fit_pos, dtype=int),
            ev1_pos=np.array(ev1_pos, dtype=int),
            ev2_pos=np.array(ev2_pos, dtype=int),
        ))
    return folds


def run_one(protocol: str, split: int, seed: int, device: str, data: dict, save_outputs: bool = True):
    t0 = time.monotonic()
    set_seed(seed)
    cond = data["cond"]
    genes = data["genes"]
    ci = data["ci"]
    gi = data["gi"]
    Y_all = data["Y_all"]
    ctrl = data["ctrl"]

    role_obj = json.loads((R / f"splits/{protocol}_{split}.json").read_text())
    roles = role_obj["roles"]
    tr_idx = np.array([ci[c] for c, r in roles.items() if r == "train"], dtype=int)
    va_idx = np.array([ci[c] for c, r in roles.items() if r == "validation"], dtype=int)
    te_idx = np.array([ci[c] for c, r in roles.items() if r == "test"], dtype=int)
    assert not (set(tr_idx) & set(va_idx)) and not (set(tr_idx) & set(te_idx)) and not (set(va_idx) & set(te_idx))

    tr_conds = cond[tr_idx].tolist()
    va_conds = cond[va_idx].tolist()
    te_conds = cond[te_idx].tolist()

    # Strictly mask out test labels
    Y_tr = Y_all[tr_idx].copy()
    Y_va = Y_all[va_idx].copy()

    # Precompute condition embeddings (strictly unsupervised GenePT + 24-ch prior SVD)
    X_tr = build_condition_embeddings(data, tr_conds)
    X_va = build_condition_embeddings(data, va_conds)
    X_te = build_condition_embeddings(data, te_conds)

    # 1. Fit full Agent-Comb on train
    agent_model = fit_agent_comb(data, tr_idx, Y_tr, seed=split * 100 + seed)
    agent_va = predict_agent_comb(agent_model, data, va_conds)
    agent_te = predict_agent_comb(agent_model, data, te_conds)

    # 2. Fit Post-MPN on train (early stopping on val)
    post_model, post_info = fit_post_mpn(
        X_tr, Y_tr, tr_conds, X_va, Y_va, va_conds, gi, device=device,
        seed=split * 100 + seed * 10 + 7,
    )
    post_va = predict_post_mpn(post_model, X_va, device=device)
    post_te = predict_post_mpn(post_model, X_te, device=device)

    # 3. Ternary simplex weights:
    #    - u=0 (0/2 unseen and random): fit strictly on validation set
    #    - u=1, u=2 (combination only): fit strictly via gene-grouped inner OOF on train!
    w0 = fit_ternary_simplex(agent_va, post_va, Y_va, va_conds, gi, prior_w=(0.6, 0.4), reg=1e-3)
    weights = {"0": list(w0)}
    oof_stats = {}

    if protocol == "combination":
        oof_a = {1: [], 2: []}
        oof_p = {1: [], 2: []}
        oof_y = {1: [], 2: []}
        oof_c = {1: [], 2: []}
        # Repeat 3-fold gene-grouped OOF with 2 gene partitions for realistic 1/2 and 2/2 uncertainty estimation
        for rep in range(2):
            folds = make_gene_grouped_oof_folds(tr_conds, seed=split * 1000 + seed * 31 + rep * 7, n_folds=3)
            for fk, fd in enumerate(folds):
                ev_all = np.concatenate([fd["ev1_pos"], fd["ev2_pos"]])
                if len(ev_all) == 0 or len(fd["fit_pos"]) < 10:
                    continue
                f_tr_idx = tr_idx[fd["fit_pos"]]
                f_Y_tr = Y_tr[fd["fit_pos"]]
                f_c_tr = [tr_conds[p] for p in fd["fit_pos"]]
                f_X_tr = X_tr[fd["fit_pos"]]

                am = fit_agent_comb(data, f_tr_idx, f_Y_tr, seed=split * 100 + seed + rep * 17 + fk)
                # Use the actual val set (0/2) as early-stopping reference? NO, avoid touching val genes if held_g overlaps!
                # Filter val rows that don't use held-out genes for strictly uncontaminated early stopping.
                safe_va_mask = np.array([all(g not in fd["held_g"] for g in c.split("_")) for c in va_conds], dtype=bool)
                f_X_va = X_va[safe_va_mask] if safe_va_mask.any() else None
                f_Y_va = Y_va[safe_va_mask] if safe_va_mask.any() else None
                f_c_va = [c for c, ok in zip(va_conds, safe_va_mask) if ok]
                pm, _ = fit_post_mpn(
                    f_X_tr, f_Y_tr, f_c_tr, f_X_va, f_Y_va, f_c_va, gi, device=device,
                    seed=split * 100 + seed * 10 + rep * 13 + fk,
                    epochs=200, patience=35,
                )

                for u_key, pos_arr in [(1, fd["ev1_pos"]), (2, fd["ev2_pos"])]:
                    if len(pos_arr) == 0:
                        continue
                    qc = [tr_conds[p] for p in pos_arr]
                    oof_a[u_key].append(predict_agent_comb(am, data, qc))
                    oof_p[u_key].append(predict_post_mpn(pm, X_tr[pos_arr], device=device))
                    oof_y[u_key].append(Y_tr[pos_arr])
                    oof_c[u_key].extend(qc)

        for u_key, p_w, reg in [(1, (0.55, 0.45), 2e-3), (2, (0.35, 0.35), 2e-2)]:
            if oof_y[u_key]:
                oa = np.concatenate(oof_a[u_key], axis=0)
                op = np.concatenate(oof_p[u_key], axis=0)
                oy = np.concatenate(oof_y[u_key], axis=0)
                wu = fit_ternary_simplex(oa, op, oy, oof_c[u_key], gi, prior_w=p_w, reg=reg)
                oof_stats[str(u_key)] = dict(
                    n_oof=len(oof_c[u_key]),
                    agent_oof_nmse=float(np.mean([eval_metrics(cn, a, y, gi)["nMSE"] for cn, a, y in zip(oof_c[u_key], oa, oy)])),
                    post_oof_nmse=float(np.mean([eval_metrics(cn, p, y, gi)["nMSE"] for cn, p, y in zip(oof_c[u_key], op, oy)])),
                )
            else:
                wu = p_w
                oof_stats[str(u_key)] = dict(n_oof=0)
            weights[str(u_key)] = list(wu)

    # 4. Compute Full_Comb_v2 predictions on test (using only known training-gene membership!)
    tr_genes = set(g for c in tr_conds for g in c.split("_"))
    full_te = np.zeros_like(agent_te)
    te_unseen = []
    for j, c in enumerate(te_conds):
        u = sum(g not in tr_genes for g in c.split("_")) if "_" in c else int(c not in tr_genes)
        te_unseen.append(u)
        wk = str(u) if str(u) in weights else "0"
        w1, w2 = weights[wk]
        full_te[j] = w1 * agent_te[j] + w2 * post_te[j]

    elapsed = time.monotonic() - t0

    # Quick summary printout (for logging only; official Table III uses common covered conditions!)
    if save_outputs:
        tag = f"{protocol}_{split}_{seed}"
        mdir = OUT_ROOT / "models" / tag
        mdir.mkdir(parents=True, exist_ok=True)
        torch.save(dict(state_dict=post_model.state_dict(), in_dim=X_tr.shape[1], out_dim=Y_tr.shape[1], info=post_info), mdir / "post_mpn.pt")
        joblib.dump(dict(agent_comb=agent_model, weights=weights, channel_names=data["ch_names"], control=ctrl, genes=genes), mdir / "agent_comb.joblib", compress=3)
        np.savez_compressed(
            OUT_ROOT / "predictions" / f"{tag}.npz",
            conditions=np.array(te_conds),
            genes=genes,
            Agent_Comb=agent_te.astype(np.float32),
            Post_MPN=post_te.astype(np.float32),
            Full_Comb_v2=full_te.astype(np.float32),
        )
        cfg = dict(
            protocol=protocol, split=split, seed=seed,
            device=device, seconds=elapsed,
            n_train=len(tr_idx), n_val=len(va_idx), n_test=len(te_idx),
            post_info=post_info,
            agent_phi_coeffs=agent_model["phi_c"].tolist(),
            agent_channel_weights=dict(zip(["mean"] + data["ch_names"], agent_model["cw"].tolist())),
            fusion_weights_ternary=weights,
            oof_stats=oof_stats,
            test_labels_used=False,
        )
        (mdir / "configuration.json").write_text(json.dumps(cfg, indent=2))

        rows = []
        for j, (c, u) in enumerate(zip(te_conds, te_unseen)):
            y = Y_all[te_idx[j]]
            for mname, arr in [("Agent_Comb", agent_te), ("Post_MPN", post_te), ("Full_Comb_v2", full_te)]:
                met = eval_metrics(c, arr[j], y, gi)
                rows.append(dict(protocol=protocol, split=split, seed=seed, condition=c, unseen=u, method=mname, **met))
        with (OUT_ROOT / "metrics" / f"{tag}.tsv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), delimiter="\t")
            w.writeheader()
            w.writerows(rows)

    # Print brief per-unseen summary
    msg = []
    for u in sorted(set(te_unseen)):
        idx_u = [j for j, uu in enumerate(te_unseen) if uu == u]
        for mname, arr in [("Agent", agent_te), ("Post", post_te), ("Full", full_te)]:
            nmses = [eval_metrics(te_conds[j], arr[j], Y_all[te_idx[j]], gi)["nMSE"] for j in idx_u]
            rs = [eval_metrics(te_conds[j], arr[j], Y_all[te_idx[j]], gi)["de20_pearson"] for j in idx_u]
            msg.append(f"u{u}:{mname}={np.mean(nmses):.4f}/{np.nanmean(rs):.4f}")
    print(
        f"COMB_V2_DONE {protocol}_{split}_{seed} sec={elapsed:.1f} val_ep={post_info['best_epoch']} "
        f"w={json.dumps({k:[round(x,3) for x in v] for k,v in weights.items()})} "
        + " ".join(msg),
        flush=True,
    )
    return dict(protocol=protocol, split=split, seed=seed, seconds=elapsed, weights=weights)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", choices=["random", "combination", "all"], default="all")
    ap.add_argument("--splits", default="120701,120702,120703")
    ap.add_argument("--seeds", default="1,2,3")
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    for sub in ["models", "predictions", "metrics", "figures", "logs"]:
        (OUT_ROOT / sub).mkdir(parents=True, exist_ok=True)

    device = args.device if torch.cuda.is_available() else "cpu"
    print(f"Loading data and priors (device={device})...", flush=True)
    data = load_data_and_priors()
    protocols = ["random", "combination"] if args.protocol == "all" else [args.protocol]
    splits = [int(x) for x in args.splits.split(",")]
    seeds = [int(x) for x in args.seeds.split(",")]

    t_all = time.monotonic()
    for p in protocols:
        for sp in splits:
            for sd in seeds:
                run_one(p, sp, sd, device, data, save_outputs=True)
    print(f"ALL_DONE total_seconds={time.monotonic()-t_all:.1f}", flush=True)


if __name__ == "__main__":
    main()
