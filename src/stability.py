"""Stability of the K=7 solution.

(a) Seed sensitivity: refit with other random_state values, ARI against the main model (seed 42).
(b) Subsampling: draw 80% of documents without replacement (one draw per subsample seed),
    refit K-Means (same settings, random_state=42) on the subsample, and compute ARI against
    the main model's labels on the same documents.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

from cluster import kmeans


def seed_stability(X, ref_labels, cfg: dict, log) -> pd.DataFrame:
    k = cfg["kmeans"]["final_k"]
    rows = []
    for s in cfg["stability"]["seeds"]:
        km = kmeans(k, cfg, random_state=s)
        lab = km.fit_predict(X)
        ari = adjusted_rand_score(ref_labels, lab)
        rows.append({"seed": s, "ari_vs_seed42": float(ari), "inertia": float(km.inertia_),
                     "sizes": " ".join(map(str, sorted(np.bincount(lab, minlength=k), reverse=True)))})
        log.info(f"[seed] {s:5d} ARI={ari:.4f} inertia={km.inertia_:.2f}")
    return pd.DataFrame(rows)


def subsample_stability(X, ref_labels, cfg: dict, log) -> pd.DataFrame:
    k = cfg["kmeans"]["final_k"]
    frac = cfg["stability"]["subsample_fraction"]
    n = X.shape[0]
    m = int(round(frac * n))
    rows = []
    for s in cfg["stability"]["subsample_seeds"]:
        idx = np.random.RandomState(s).choice(n, size=m, replace=False)
        lab = kmeans(k, cfg).fit_predict(X[idx])
        ari = adjusted_rand_score(ref_labels[idx], lab)
        rows.append({"subsample_seed": s, "n_docs": m, "ari_vs_full": float(ari)})
        log.info(f"[subsample] seed={s:2d} n={m} ARI={ari:.4f}")
    return pd.DataFrame(rows)
