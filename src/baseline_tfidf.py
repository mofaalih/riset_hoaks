"""Baseline: corpus-level TF-IDF vectors + K-Means with the same K-Means settings."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import adjusted_rand_score, silhouette_score

from cluster import k_sweep, kmeans
from keywords import sastrawi_stopwords


def run_baseline(texts: pd.Series, cfg: dict, log, indobert_labels: np.ndarray | None = None):
    bc = cfg["baseline_tfidf"]
    vec = TfidfVectorizer(stop_words=sastrawi_stopwords(), ngram_range=tuple(bc["ngram_range"]),
                          min_df=bc["min_df"], max_df=bc["max_df"])
    X = vec.fit_transform(texts.tolist())
    log.info(f"Baseline TF-IDF matrix: {X.shape[0]} x {X.shape[1]} (nnz={X.nnz})")

    sweep = k_sweep(X, cfg, log, tag="[TF-IDF] ")

    k = cfg["kmeans"]["final_k"]
    km = kmeans(k, cfg)
    labels = km.fit_predict(X)
    terms = np.array(vec.get_feature_names_out())
    rows = []
    for c in range(k):
        top = km.cluster_centers_[c].argsort()[::-1][: bc["top_terms"]]
        for rank, j in enumerate(top, start=1):
            rows.append({"cluster": c, "rank": rank, "term": terms[j],
                         "centroid_weight": float(km.cluster_centers_[c][j])})
    final = {
        "k": k,
        "vocabulary_size": int(X.shape[1]),
        "inertia": float(km.inertia_),
        "silhouette_euclidean": float(silhouette_score(X, labels, metric="euclidean")),
        "cluster_sizes": np.bincount(labels, minlength=k).tolist(),
    }
    if indobert_labels is not None:
        final["ari_vs_indobert_k7"] = float(adjusted_rand_score(indobert_labels, labels))
    return sweep, final, pd.DataFrame(rows), labels
