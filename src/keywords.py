"""Per-cluster TF-IDF keywords, identical to Step 15 of the Colab notebook.

For each cluster, a TfidfVectorizer(max_features=15, stop_words=Sastrawi, ngram_range=(1,1))
is fit on that cluster's documents only, and the 15 retained terms are ranked by their
mean TF-IDF over the cluster's documents. Note that max_features keeps the 15 terms with
the highest raw term frequency in the cluster; the mean TF-IDF only orders them.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer


def sastrawi_stopwords() -> list[str]:
    from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory
    return StopWordRemoverFactory().get_stop_words()


def cluster_keywords(texts: pd.Series, labels: np.ndarray, cfg: dict) -> pd.DataFrame:
    kc = cfg["keywords"]
    stop = sastrawi_stopwords()
    rows = []
    for c in range(int(labels.max()) + 1):
        docs = texts[labels == c].tolist()
        vec = TfidfVectorizer(max_features=kc["max_features"], stop_words=stop,
                              ngram_range=tuple(kc["ngram_range"]))
        M = vec.fit_transform(docs)
        scores = np.asarray(M.mean(axis=0)).flatten()
        terms = np.array(vec.get_feature_names_out())
        order = scores.argsort()[::-1][: kc["top_n"]]
        for rank, j in enumerate(order, start=1):
            rows.append({"cluster": c, "rank": rank, "term": terms[j], "mean_tfidf": float(scores[j])})
    return pd.DataFrame(rows)


def match_to_reference(kw: pd.DataFrame, sizes: list[int], cfg: dict) -> pd.DataFrame:
    """Match local clusters to the Colab clusters by keyword-set Jaccard (Hungarian)."""
    from scipy.optimize import linear_sum_assignment
    ref_kw = {int(k): set(map(str, v)) for k, v in cfg["reference"]["keywords"].items()}
    ref_sizes = cfg["reference"]["cluster_sizes"]
    local = {c: set(g["term"]) for c, g in kw.groupby("cluster")}
    L, R = sorted(local), sorted(ref_kw)
    J = np.array([[len(local[a] & ref_kw[b]) / len(local[a] | ref_kw[b]) for b in R] for a in L])
    ri, ci = linear_sum_assignment(-J)
    rows = []
    for a, b in zip(ri, ci):
        rows.append({"local_cluster": L[a], "local_size": sizes[L[a]], "reference_cluster": R[b],
                     "reference_size": ref_sizes[R[b]], "keyword_jaccard": float(J[a, b]),
                     "shared_keywords": len(local[L[a]] & ref_kw[R[b]])})
    return pd.DataFrame(rows).sort_values("local_cluster").reset_index(drop=True)
