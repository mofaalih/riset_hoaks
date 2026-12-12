"""Run the full pipeline: data -> embeddings (cached) -> K sweep -> K=7 model -> keywords ->
stability -> TF-IDF baseline -> figures -> results.json + RESULTS.md.

Usage:  python run_all.py               # full pipeline
        python run_all.py --embed-only  # stop after the embeddings are saved
"""
from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from common import ensure_dirs, get_logger, load_config, rpath, save_json  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--embed-only", action="store_true",
                    help="compute (or load) the embeddings and token counts, then stop")
    args = ap.parse_args()
    t_start = time.time()
    cfg = load_config()
    ensure_dirs(cfg)
    out = rpath(cfg["paths"]["outputs"])
    tables, figs, private = (rpath(cfg["paths"][k]) for k in ("tables", "figures", "private"))
    log = get_logger(out / "run_log.txt")
    np.random.seed(cfg["seed"])

    from env_info import env_info
    R: dict = {"run": {"started": datetime.now().isoformat(timespec="seconds")},
               "config": cfg, "reference": cfg["reference"]}
    R["environment"] = env_info()
    log.info(f"Environment: Python {R['environment']['python']}, device={R['environment']['device']}")

    # 1. Data
    from data import load_corpus
    df, counts = load_corpus(cfg)
    R["cleaning"] = counts
    log.info(f"Cleaning: {counts['raw_rows']} -> {counts['final_documents']} documents "
             f"(short={counts['dropped_short']}, duplicates={counts['dropped_duplicates']})")
    texts = df[cfg["data"]["text_column"]].astype(str)

    # 2. Embeddings + token counts
    from embed import get_embeddings, load_model, token_counts
    model = load_model(cfg)
    log.info(f"Model loaded: {cfg['model']['name']} @ {cfg['model']['revision'][:10]} on {model.device}, "
             f"max_seq_length={model.max_seq_length}")
    R["tokens"] = token_counts(model, texts.tolist())
    log.info(f"Tokens: mean={R['tokens']['with_special']['mean']:.1f} (with special), "
             f"over {R['tokens']['max_seq_length']}: {R['tokens']['n_over_max_seq_length']}")
    X, R["embeddings"] = get_embeddings(cfg, texts.tolist(), model, log)
    del model
    if args.embed_only:
        R["run"]["finished"] = datetime.now().isoformat(timespec="seconds")
        R["run"]["total_minutes"] = (time.time() - t_start) / 60
        save_json({k: R[k] for k in ("run", "environment", "cleaning", "tokens", "embeddings")},
                  out / "embed_info.json")
        log.info(f"--embed-only: embeddings at {R['embeddings']['path']}; "
                 f"details in outputs/embed_info.json. Stopping.")
        return

    # 3. K sweep
    from cluster import final_model, k_sweep, nearest_to_centroid, pca_2d
    sweep = k_sweep(X, cfg, log)
    sweep.to_csv(tables / "k_selection_indobert.csv", index=False)
    R["k_sweep"] = sweep.to_dict(orient="records")

    # 4. Final model
    km, labels, R["final_model"] = final_model(X, cfg)
    log.info(f"K=7: inertia={R['final_model']['inertia']:.2f}, "
             f"sil_euc={R['final_model']['silhouette_euclidean']:.4f}, "
             f"sil_cos={R['final_model']['silhouette_cosine']:.4f}, sizes={R['final_model']['cluster_sizes']}")
    nearest = nearest_to_centroid(X, labels, km, df, cfg)
    nearest.drop(columns=["title"]).to_csv(tables / "nearest_to_centroid_k7.csv", index=False)
    nearest.to_csv(private / "nearest_to_centroid_k7_with_titles.csv", index=False)
    pd.DataFrame({"doc_index": np.arange(len(df)), "url": df[cfg["data"]["url_column"]],
                  "cluster": labels}).to_csv(private / "cluster_assignments_k7.csv", index=False)
    pd.DataFrame({"cluster": range(len(R["final_model"]["cluster_sizes"])),
                  "size": R["final_model"]["cluster_sizes"]}).to_csv(tables / "cluster_sizes_k7.csv", index=False)

    Z, evr = pca_2d(X, cfg)
    R["pca"] = {"pc1_pct": float(evr[0] * 100), "pc2_pct": float(evr[1] * 100),
                "total_pct": float(evr.sum() * 100)}
    log.info(f"PCA 2D explained variance: {R['pca']['total_pct']:.2f}%")

    # 5. Keywords + matching to Colab clusters
    from keywords import cluster_keywords, match_to_reference, sastrawi_stopwords
    kw = cluster_keywords(texts, labels, cfg)
    kw.to_csv(tables / "keywords_k7.csv", index=False)
    match = match_to_reference(kw, R["final_model"]["cluster_sizes"], cfg)
    match.to_csv(tables / "cluster_matching_vs_colab.csv", index=False)
    names = {int(r.local_cluster): cfg["cluster_names"][int(r.reference_cluster)] for r in match.itertuples()}
    R["cluster_names_local"] = {str(k): v for k, v in names.items()}
    R["cluster_matching"] = match.to_dict(orient="records")
    identity = bool((match["local_cluster"] == match["reference_cluster"]).all())
    same_sizes = R["final_model"]["cluster_sizes"] == cfg["reference"]["cluster_sizes"]
    if identity and same_sizes:
        R["matching_note"] = ("Cluster numbering and sizes are identical to the Colab run, so the "
                              "Colab topic names apply directly.")
    elif identity:
        R["matching_note"] = ("Each local cluster matches the Colab cluster with the same number, "
                              "but the sizes differ (see table); topic names follow that match.")
    else:
        R["matching_note"] = ("Cluster numbering differs from the Colab run. Topic names were assigned "
                              "through the keyword-overlap matching shown in the table.")
    log.info(R["matching_note"])

    # 6. Stability
    from stability import seed_stability, subsample_stability
    seed_df = seed_stability(X, labels, cfg, log)
    sub_df = subsample_stability(X, labels, cfg, log)
    seed_df.to_csv(tables / "stability_seeds_k7.csv", index=False)
    sub_df.to_csv(tables / "stability_subsample_k7.csv", index=False)
    R["stability"] = {
        "seeds": seed_df.to_dict(orient="records"),
        "seed_ari_mean": float(seed_df["ari_vs_seed42"].mean()),
        "seed_ari_sd": float(seed_df["ari_vs_seed42"].std(ddof=1)),
        "subsample": sub_df.to_dict(orient="records"),
        "subsample_ari_mean": float(sub_df["ari_vs_full"].mean()),
        "subsample_ari_sd": float(sub_df["ari_vs_full"].std(ddof=1)),
        "subsample_ari_median": float(sub_df["ari_vs_full"].median()),
        "subsample_n_below_0_90": int((sub_df["ari_vs_full"] < 0.90).sum()),
        "subsample_ari_min": float(sub_df["ari_vs_full"].min()),
        "subsample_ari_max": float(sub_df["ari_vs_full"].max()),
    }

    # 7. Baseline TF-IDF
    from baseline_tfidf import run_baseline
    b_sweep, b_final, b_terms, _ = run_baseline(texts, cfg, log, indobert_labels=labels)
    b_sweep.to_csv(tables / "k_selection_tfidf_baseline.csv", index=False)
    b_terms.to_csv(tables / "baseline_tfidf_top_terms_k7.csv", index=False)
    R["baseline_tfidf"] = {**b_final, "k_sweep": b_sweep.to_dict(orient="records")}

    # 8. Figures
    import figures as F
    R["figures"] = [
        F.fig1_length_hist(df["jumlah_kata"].values, figs),
        F.fig2_k_selection(sweep, cfg["kmeans"]["final_k"], figs),
        F.fig3_cluster_sizes(R["final_model"]["cluster_sizes"], figs),
        F.fig4_wordclouds(texts, labels, names, sastrawi_stopwords(), figs),
        F.fig5_pca(Z, evr, labels, figs),
    ]
    log.info(f"Figures written: {R['figures']}")

    # 9. Comparison with the paper
    ref = cfg["reference"]
    k7 = sweep.set_index("k").loc[cfg["kmeans"]["final_k"]]

    def row(item, ours, paper, fmt):
        diff = ours - paper
        return {"Quantity": item, "This run": fmt.format(ours), "Paper / Colab": fmt.format(paper),
                "Difference": ("{:+" + fmt[2:]).format(diff),
                "Match": "yes" if fmt.format(ours) == fmt.format(paper) else "no"}

    R["comparison"] = [
        row("Documents after cleaning", counts["final_documents"], ref["n_final"], "{:,}"),
        row("WCSS, K=7", float(k7["inertia"]), ref["sweep"][7]["inertia"], "{:,.2f}"),
        row("Silhouette (Euclidean), K=7", float(k7["silhouette"]), ref["sweep"][7]["silhouette"], "{:.4f}"),
        row("PCA 2D explained variance (%)", R["pca"]["total_pct"], ref["pca_explained_variance_pct"], "{:.2f}"),
        row("Mean tokens per document (with special)", R["tokens"]["with_special"]["mean"], ref["tokens_mean"], "{:.1f}"),
        row("Documents > 512 tokens", R["tokens"]["n_over_max_seq_length"], ref["tokens_over_512"], "{:,}"),
        row("Baseline TF-IDF Silhouette, K=7", b_final["silhouette_euclidean"], ref["baseline_k7_silhouette"], "{:.4f}"),
        row("Baseline TF-IDF largest cluster, K=7", max(b_final["cluster_sizes"]), ref["baseline_k7_largest_cluster"], "{:,}"),
    ]
    for c_local, (ours, theirs) in enumerate(zip(R["final_model"]["cluster_sizes"], ref["cluster_sizes"])):
        R["comparison"].append(row(f"Size of cluster {c_local} (same number)", ours, theirs, "{:,}"))

    R["run"]["finished"] = datetime.now().isoformat(timespec="seconds")
    R["run"]["total_minutes"] = (time.time() - t_start) / 60

    # results.json holds no dataset text (titles live only under outputs/private/)
    save_json(R, out / "results.json")
    T = {"sweep": sweep, "match": match, "keywords": kw, "nearest": nearest, "seed_stab": seed_df,
         "sub_stab": sub_df, "baseline_sweep": b_sweep, "baseline_terms": b_terms}
    from report import build_report
    (out / "RESULTS.md").write_text(build_report(R, T, include_titles=False), encoding="utf-8")
    (private / "RESULTS_full.md").write_text(build_report(R, T, include_titles=True), encoding="utf-8")
    log.info(f"Done in {R['run']['total_minutes']:.1f} min. See outputs/RESULTS.md")


if __name__ == "__main__":
    main()
