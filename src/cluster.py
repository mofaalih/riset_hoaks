"""K-Means on the embeddings: K sweep, final model, centroid-nearest documents, PCA."""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score


def kmeans(k: int, cfg: dict, random_state: int | None = None) -> KMeans:
    kc = cfg["kmeans"]
    rs = kc["random_state"] if random_state is None else random_state
    return KMeans(n_clusters=k, random_state=rs, n_init=kc["n_init"])


def k_sweep(X, cfg: dict, log, tag: str = "") -> pd.DataFrame:
    """Inertia and full-data Euclidean Silhouette (no sampling) for K = k_min..k_max."""
    rows = []
    for k in range(cfg["kmeans"]["k_min"], cfg["kmeans"]["k_max"] + 1):
        t0 = time.time()
        km = kmeans(k, cfg)
        labels = km.fit_predict(X)
        sil = silhouette_score(X, labels, metric="euclidean")
        sizes = np.bincount(labels, minlength=k)
        rows.append({"k": k, "inertia": float(km.inertia_), "silhouette": float(sil),
                     "n_iter": int(km.n_iter_), "largest_cluster": int(sizes.max()),
                     "smallest_cluster": int(sizes.min()),
                     "sizes": " ".join(map(str, sizes))})
        log.info(f"{tag}K={k:2d} | inertia={km.inertia_:.2f} | silhouette={sil:.4f} "
                 f"| {time.time()-t0:.0f}s")
    return pd.DataFrame(rows)


def final_model(X, cfg: dict) -> tuple[KMeans, np.ndarray, dict]:
    k = cfg["kmeans"]["final_k"]
    km = kmeans(k, cfg)
    labels = km.fit_predict(X)
    out = {
        "k": k,
        "inertia": float(km.inertia_),
        "silhouette_euclidean": float(silhouette_score(X, labels, metric="euclidean")),
        "silhouette_cosine": float(silhouette_score(X, labels, metric="cosine")),
        "cluster_sizes": np.bincount(labels, minlength=k).tolist(),
    }
    return km, labels, out


def nearest_to_centroid(X, labels, km: KMeans, df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Same procedure as notebook Step 16: Euclidean distance to the cluster centroid."""
    n = cfg["nearest_docs"]["n"]
    tcol, ucol = cfg["data"]["title_column"], cfg["data"]["url_column"]
    rows = []
    for c in range(km.n_clusters):
        idx = np.where(labels == c)[0]
        d = np.linalg.norm(X[idx] - km.cluster_centers_[c], axis=1)
        for rank, j in enumerate(idx[np.argsort(d)[:n]], start=1):
            rows.append({"cluster": c, "rank": rank, "doc_index": int(j),
                         "distance": float(np.linalg.norm(X[j] - km.cluster_centers_[c])),
                         "url": df.loc[j, ucol], "title": df.loc[j, tcol]})
    return pd.DataFrame(rows)


def pca_2d(X, cfg: dict) -> tuple[np.ndarray, np.ndarray]:
    p = PCA(n_components=cfg["pca"]["n_components"], random_state=cfg["pca"]["random_state"])
    Z = p.fit_transform(X)
    return Z, p.explained_variance_ratio_
