"""ViCA: label-free anomaly score calibration across views and products (NumPy and SciPy only).

Scores follow the convention that higher means more anomalous. Image features are unit-length
vectors arranged as `(N, D)` arrays. Score arrays can be 1D `(N,)` or 2D `(num_detectors, N)`.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import rankdata


def neighborhood_size(n_ref: int) -> int:
    """Default neighborhood size M = min(200, max(16, round(0.2 * N)))."""
    return min(min(200, max(16, int(round(0.2 * n_ref)))), n_ref)


def normalize_rows(features: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """L2-normalize rows of a feature matrix."""
    x = np.asarray(features, dtype=np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), eps)


def nearest_neighbors(
    test_features: np.ndarray,
    ref_features: np.ndarray,
    m: int | None = None,
    batch_size: int = 1024,
) -> tuple[np.ndarray, np.ndarray]:
    """Return `(idx, dist)` of the `m` nearest reference vectors by cosine distance."""
    te = normalize_rows(test_features)
    tr = normalize_rows(ref_features)
    if m is None:
        m = neighborhood_size(len(tr))
    m = min(int(m), len(tr))
    n_test = len(te)
    idx_out = np.empty((n_test, m), dtype=np.int32)
    dist_out = np.empty((n_test, m), dtype=np.float32)
    tr_t = tr.T
    for st in range(0, n_test, batch_size):
        ed = min(st + batch_size, n_test)
        sim = te[st:ed] @ tr_t
        part = np.argpartition(-sim, m - 1, axis=1)[:, :m]
        part_sim = np.take_along_axis(sim, part, axis=1)
        order = np.argsort(-part_sim, axis=1)
        top_idx = np.take_along_axis(part, order, axis=1)
        top_sim = np.take_along_axis(part_sim, order, axis=1)
        idx_out[st:ed] = top_idx
        dist_out[st:ed] = np.maximum(1.0 - top_sim, 1e-9)
    return idx_out, dist_out


def vica_from_neighbors(
    test_scores: np.ndarray,
    ref_scores: np.ndarray,
    neighbor_idx: np.ndarray,
    neighbor_dist: np.ndarray | None = None,
    weighted: bool = False,
    bandwidth_k: int = 16,
    eps: float = 1e-12,
) -> np.ndarray:
    """Calibrate test scores using precomputed reference neighbor indices (and distances)."""
    te = np.asarray(test_scores, dtype=np.float64)
    tr = np.asarray(ref_scores, dtype=np.float64)
    squeeze = te.ndim == 1
    if squeeze:
        te = te[None, :]
        tr = tr[None, :]
    loc = tr[:, neighbor_idx]  # (D, N_test, M)
    if weighted:
        if neighbor_dist is None:
            raise ValueError("neighbor_dist is required when weighted=True")
        d = np.maximum(np.asarray(neighbor_dist, dtype=np.float64), 1e-9)
        k = min(int(bandwidth_k), d.shape[1]) - 1
        d_k = np.sort(d, axis=1)[:, [k]]
        w = np.exp(-d / d_k)
        w = w / w.sum(axis=1, keepdims=True)
        mu = (loc * w[None, :, :]).sum(axis=2)
        var = ((loc - mu[:, :, None]) ** 2 * w[None, :, :]).sum(axis=2)
        sd = np.sqrt(np.maximum(var, eps))
    else:
        mu = loc.mean(axis=2)
        sd = np.maximum(loc.std(axis=2, ddof=0), eps)
    cal = (te - mu) / sd
    return cal[0] if squeeze else cal


def vica(
    test_scores: np.ndarray,
    ref_scores: np.ndarray,
    test_features: np.ndarray,
    ref_features: np.ndarray,
    m: int | None = None,
    weighted: bool = False,
    bandwidth_k: int = 16,
    eps: float = 1e-12,
) -> np.ndarray:
    """Calibrate anomaly scores without product or camera labels."""
    idx, dist = nearest_neighbors(test_features, ref_features, m=m)
    return vica_from_neighbors(
        test_scores, ref_scores, idx, dist,
        weighted=weighted, bandwidth_k=bandwidth_k, eps=eps,
    )


def group_standardize(
    test_scores: np.ndarray,
    ref_scores: np.ndarray,
    test_group: np.ndarray,
    ref_group: np.ndarray,
    eps: float = 1e-12,
) -> np.ndarray:
    """Standardize test scores using known group labels (e.g., product or camera)."""
    te = np.asarray(test_scores, dtype=np.float64)
    tr = np.asarray(ref_scores, dtype=np.float64)
    squeeze = te.ndim == 1
    if squeeze:
        te = te[None, :]
        tr = tr[None, :]
    out = np.empty_like(te)
    for g in np.unique(test_group):
        m_te = test_group == g
        m_tr = ref_group == g
        vals = tr[:, m_tr]
        mu = vals.mean(axis=1, keepdims=True)
        sd = np.maximum(vals.std(axis=1, ddof=0, keepdims=True), eps)
        out[:, m_te] = (te[:, m_te] - mu) / sd
    return out[0] if squeeze else out


def pool_views(
    scores: np.ndarray,
    item_ids: np.ndarray,
    rule: str = "top2",
) -> tuple[np.ndarray, np.ndarray]:
    """Pool view-level scores into one score per physical item (`top2`, `max`, or `mean`)."""
    s = np.asarray(scores, dtype=np.float64)
    items = np.asarray(item_ids)
    unique_ids, inv = np.unique(items, return_inverse=True)
    order = np.argsort(inv, kind="stable")
    counts = np.bincount(inv)
    bounds = np.r_[0, np.cumsum(counts)]
    out = np.empty(len(unique_ids), dtype=np.float64)
    for i in range(len(unique_ids)):
        vals = s[order[bounds[i]:bounds[i + 1]]]
        if rule == "max":
            out[i] = vals.max()
        elif rule == "mean":
            out[i] = vals.mean()
        elif rule == "top2":
            if len(vals) == 1:
                out[i] = vals[0]
            else:
                top = np.partition(vals, -2)[-2:]
                out[i] = top.mean()
        else:
            raise ValueError(f"Unknown pooling rule: {rule}")
    return unique_ids, out


def auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Tie-aware AUROC in [0, 1]."""
    y = np.asarray(labels, dtype=bool)
    p, n = int(y.sum()), int((~y).sum())
    ranks = rankdata(scores)
    return float((ranks[y].sum() - p * (p + 1) / 2.0) / (p * n))


def _pr_curve(scores: np.ndarray, labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Precision and recall at every distinct score threshold (matching scikit-learn)."""
    y = np.asarray(labels, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    order = np.argsort(-s, kind="mergesort")
    y_sorted = y[order]
    s_sorted = s[order]
    distinct = np.r_[np.flatnonzero(np.diff(s_sorted)), len(y_sorted) - 1]
    tps = np.cumsum(y_sorted)[distinct]
    fps = 1 + distinct - tps
    precision = np.r_[(tps / (tps + fps))[::-1], 1.0]
    recall = np.r_[(tps / tps[-1])[::-1], 0.0]
    return precision, recall


def average_precision(scores: np.ndarray, labels: np.ndarray) -> float:
    """Exact step-wise average precision in [0, 1]."""
    precision, recall = _pr_curve(scores, labels)
    return float(-np.sum(np.diff(recall) * precision[:-1]))


def f1_max(scores: np.ndarray, labels: np.ndarray) -> float:
    """Maximum F1 score along the precision-recall curve in [0, 1]."""
    precision, recall = _pr_curve(scores, labels)
    denom = np.maximum(precision + recall, 1e-12)
    return float(np.max(2.0 * precision * recall / denom))


def fpr_at_recall(scores: np.ndarray, labels: np.ndarray, recall_pct: int = 90) -> float:
    """Lowest FPR (in [0, 1]) reaching at least `recall_pct`% recall (ties included)."""
    y = np.asarray(labels, dtype=bool)
    s = np.asarray(scores, dtype=np.float64)
    target = (int(recall_pct) * int(y.sum()) + 99) // 100
    cutoff = np.sort(s[y])[-target]
    return float(np.sum(s[~y] >= cutoff) / np.sum(~y))


def decompose_pairs(
    scores: np.ndarray,
    categories: np.ndarray,
    labels: np.ndarray,
) -> tuple[float, float, float, float]:
    """Exact decomposition: pooled_auroc = w * A_in + (1 - w) * A_cross (all in [0, 1])."""
    s = np.asarray(scores, dtype=np.float64)
    c = np.asarray(categories)
    y = np.asarray(labels, dtype=bool)
    cats = np.unique(c)
    good = np.zeros((len(cats), len(cats)), dtype=np.float64)
    total = np.zeros((len(cats), len(cats)), dtype=np.float64)
    for i, ci in enumerate(cats):
        pos = s[(c == ci) & y]
        for j, cj in enumerate(cats):
            neg = s[(c == cj) & (~y)]
            r = rankdata(np.r_[pos, neg])
            good[i, j] = r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2.0
            total[i, j] = len(pos) * len(neg)
    diag = np.eye(len(cats), dtype=bool)
    off = ~diag
    w = float(total[diag].sum() / total.sum())
    a_in = float(good[diag].sum() / total[diag].sum())
    a_cross = float(good[off].sum() / total[off].sum())
    pooled = float(good.sum() / total.sum())
    return pooled, w, a_in, a_cross
