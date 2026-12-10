"""
Evaluation metrics for face re-identification.

Pure numpy, no model dependencies, so they can be unit-tested in CI.

Verification (pairs of images, same person or not):
  - roc_auc                 area under the ROC curve
  - tar_at_far              true-accept rate at a fixed false-accept rate
  - best_threshold          similarity threshold that maximises F1

Identification (probe vs gallery with identity labels):
  - cmc_rank_k              Rank-k accuracy (CMC curve)
  - mean_average_precision  mAP over probes
"""

from __future__ import annotations

import numpy as np


def roc_auc(scores: np.ndarray, labels: np.ndarray) -> float:
    """AUC via the Mann-Whitney U statistic (ties count half)."""
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels).astype(bool)
    pos, neg = scores[labels], scores[~labels]
    if len(pos) == 0 or len(neg) == 0:
        raise ValueError("roc_auc needs at least one positive and one negative")
    greater = (pos[:, None] > neg[None, :]).sum()
    ties = (pos[:, None] == neg[None, :]).sum()
    return float((greater + 0.5 * ties) / (len(pos) * len(neg)))


def tar_at_far(scores: np.ndarray, labels: np.ndarray, far: float) -> tuple[float, float]:
    """
    Highest true-accept rate achievable while the false-accept rate stays <= far.

    Returns (tar, threshold). The threshold is the smallest score that is
    accepted. With n negatives the smallest non-zero FAR is 1/n, so a target
    below that resolves to FAR = 0.
    """
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels).astype(bool)
    neg = np.sort(scores[~labels])[::-1]
    pos = scores[labels]
    if len(pos) == 0 or len(neg) == 0:
        raise ValueError("tar_at_far needs positives and negatives")
    allowed = int(np.floor(far * len(neg)))  # negatives we may accept
    # accept scores strictly above the (allowed)-th highest negative
    thr = neg[allowed] if allowed < len(neg) else -np.inf
    tar = float((pos > thr).mean())
    return tar, float(thr)


def best_threshold(scores: np.ndarray, labels: np.ndarray) -> dict:
    """Threshold maximising F1 for 'accept if score >= t'."""
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels).astype(bool)
    best = {"f1": -1.0}
    for t in np.unique(scores):
        pred = scores >= t
        tp = int((pred & labels).sum())
        fp = int((pred & ~labels).sum())
        fn = int((~pred & labels).sum())
        if tp == 0:
            continue
        p, r = tp / (tp + fp), tp / (tp + fn)
        f1 = 2 * p * r / (p + r)
        if f1 > best["f1"]:
            best = {"threshold": float(t), "f1": f1, "precision": p, "recall": r}
    return best


def average_precision(ranked_relevance: np.ndarray) -> float:
    """AP of one ranked list of 0/1 relevance flags (all relevant items in list)."""
    rel = np.asarray(ranked_relevance).astype(bool)
    if rel.sum() == 0:
        return 0.0
    hits = np.cumsum(rel)
    precisions = hits[rel] / (np.flatnonzero(rel) + 1)
    return float(precisions.mean())


def _rank(probe_emb: np.ndarray, gallery_emb: np.ndarray) -> np.ndarray:
    sims = probe_emb @ gallery_emb.T
    return np.argsort(-sims, axis=1, kind="stable")


def cmc_rank_k(probe_emb, probe_ids, gallery_emb, gallery_ids, ks=(1, 5, 10)) -> dict:
    """Rank-k identification accuracy. Probes with no match in the gallery are skipped."""
    probe_ids, gallery_ids = np.asarray(probe_ids), np.asarray(gallery_ids)
    order = _rank(np.asarray(probe_emb), np.asarray(gallery_emb))
    matches = gallery_ids[order] == probe_ids[:, None]
    valid = matches.any(axis=1)
    if not valid.any():
        raise ValueError("no probe has a matching identity in the gallery")
    first = matches[valid].argmax(axis=1)
    return {f"rank{k}": float((first < k).mean()) for k in ks}


def mean_average_precision(probe_emb, probe_ids, gallery_emb, gallery_ids) -> float:
    probe_ids, gallery_ids = np.asarray(probe_ids), np.asarray(gallery_ids)
    order = _rank(np.asarray(probe_emb), np.asarray(gallery_emb))
    aps = [
        average_precision(gallery_ids[order[i]] == pid)
        for i, pid in enumerate(probe_ids)
        if (gallery_ids == pid).any()
    ]
    return float(np.mean(aps))
