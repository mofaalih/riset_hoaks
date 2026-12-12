"""Figures 1-5 (English). Figure sizes are set at print size, so 10 pt text stays 10 pt
when placed at the stated width: single column ~3.5 in, double column ~7.0 in."""
from __future__ import annotations

import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

# Validated categorical palette (fixed order, one hue per cluster).
CLUSTER_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2"]
INK = "#1f1f1f"
MUTED = "#6b6b6b"
GRID = "#e3e3e3"
DPI = 300

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10, "axes.titlesize": 10, "axes.labelsize": 10,
    "xtick.labelsize": 10, "ytick.labelsize": 10, "legend.fontsize": 10,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": INK, "ytick.color": INK,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "savefig.dpi": DPI, "savefig.bbox": "tight", "savefig.pad_inches": 0.03,
})


def _save(fig, path: Path) -> str:
    fig.savefig(path, dpi=DPI, facecolor="white")
    plt.close(fig)
    return path.name


def fig1_length_hist(words: np.ndarray, out: Path) -> str:
    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    ax.hist(words, bins=50, color=CLUSTER_COLORS[0], edgecolor="white", linewidth=0.4)
    med = float(np.median(words))
    ax.axvline(med, color=INK, linestyle="--", linewidth=1.2)
    ax.text(med + 12, ax.get_ylim()[1] * 0.92, f"Median = {med:.0f}", va="top", fontsize=10)
    ax.set_xlabel("Narrative length (words)")
    ax.set_ylabel("Number of documents")
    ax.set_title(f"n = {len(words):,}", loc="right", color=MUTED)
    ax.grid(axis="x", visible=False)
    return _save(fig, out / "fig1_length_hist.png")


def fig2_k_selection(sweep, final_k: int, out: Path) -> str:
    ks, inert, sil = sweep["k"].values, sweep["inertia"].values, sweep["silhouette"].values
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.8))
    for ax, y, lab, sub, fmt in [
        (axes[0], inert / 1e6, "WCSS (×10⁶)", "(a) Elbow method", "{:.2f}"),
        (axes[1], sil, "Mean Silhouette (Euclidean)", "(b) Silhouette coefficient", "{:.4f}"),
    ]:
        ax.plot(ks, y, color=CLUSTER_COLORS[0], linewidth=2, marker="o", markersize=5, zorder=2)
        span = y.max() - y.min()
        ax.set_ylim(y.min() - 0.08 * span, y.max() + 0.35 * span)  # headroom for the label
        i = list(ks).index(final_k)
        ax.plot(ks[i], y[i], marker="o", markersize=10, markerfacecolor="white",
                markeredgecolor=CLUSTER_COLORS[1], markeredgewidth=2, zorder=3)
        ax.annotate(f"K = {final_k}\n{fmt.format(y[i])}", (ks[i], y[i]), xytext=(8, 8),
                    textcoords="offset points", fontsize=10)
        ax.set_xticks(ks)
        ax.set_xlabel("Number of clusters (K)")
        ax.set_ylabel(lab)
        ax.set_title(sub, loc="left")
    fig.tight_layout(w_pad=2.0)
    return _save(fig, out / "fig2_k_selection.png")


def fig3_cluster_sizes(sizes: list[int], out: Path) -> str:
    k = len(sizes)
    fig, ax = plt.subplots(figsize=(4.4, 2.8))  # wide enough that 10 pt value labels do not touch
    bars = ax.bar(range(k), sizes, color=[CLUSTER_COLORS[i] for i in range(k)], width=0.72,
                  edgecolor="white", linewidth=1)
    for b, s in zip(bars, sizes):
        ax.text(b.get_x() + b.get_width() / 2, s + max(sizes) * 0.015, f"{s:,}",
                ha="center", va="bottom", fontsize=10)
    ax.set_xticks(range(k))
    ax.set_xticklabels([f"C{i}" for i in range(k)])
    ax.set_xlabel("Cluster")
    ax.set_ylabel("Number of documents")
    ax.set_ylim(0, max(sizes) * 1.15)
    ax.grid(axis="x", visible=False)
    return _save(fig, out / "fig3_cluster_sizes.png")


def fig4_wordclouds(texts, labels, names: dict[int, str], stopwords, out: Path) -> str:
    from matplotlib.colors import to_rgb
    from wordcloud import WordCloud
    k = int(labels.max()) + 1
    fig, axes = plt.subplots(2, 4, figsize=(7.0, 3.9))
    axes = axes.ravel()
    for c in range(k):
        r, g, b = (int(255 * v) for v in to_rgb(CLUSTER_COLORS[c]))
        wc = WordCloud(width=700, height=480, background_color="white", stopwords=set(stopwords),
                       random_state=42, color_func=lambda *a, **kw: f"rgb({r},{g},{b})",
                       prefer_horizontal=0.95, max_words=60)
        wc.generate(" ".join(texts[labels == c].tolist()))
        axes[c].imshow(wc, interpolation="bilinear")
        axes[c].set_title("\n".join(textwrap.wrap(f"C{c} {names[c]}", 20)), fontsize=10)
        axes[c].axis("off")
    for ax in axes[k:]:
        ax.axis("off")
    fig.tight_layout(h_pad=0.6, w_pad=0.4)
    return _save(fig, out / "fig4_wordclouds.png")


def fig5_pca(Z, evr, labels, out: Path) -> str:
    k = int(labels.max()) + 1
    fig, ax = plt.subplots(figsize=(5.5, 4.0))
    # draw large clusters first so small ones stay visible; legend keeps the 0..k-1 order
    for c in sorted(range(k), key=lambda c: -(labels == c).sum()):
        m = labels == c
        ax.scatter(Z[m, 0], Z[m, 1], s=3, alpha=0.45, color=CLUSTER_COLORS[c], linewidths=0,
                   label=f"Cluster {c}", rasterized=True)
    ax.set_xlabel(f"Principal component 1 ({evr[0]*100:.1f}% variance)")
    ax.set_ylabel(f"Principal component 2 ({evr[1]*100:.1f}% variance)")
    handles, labs = ax.get_legend_handles_labels()
    order = np.argsort([int(s.split()[-1]) for s in labs])
    leg = ax.legend([handles[i] for i in order], [labs[i] for i in order], loc="upper left",
                    bbox_to_anchor=(1.01, 1.0), frameon=False, markerscale=4, handletextpad=0.3)
    for h in leg.legend_handles:
        h.set_alpha(1)
    fig.text(0.01, -0.02, f"PC1 + PC2 explain {sum(evr)*100:.2f}% of the variance.\n"
             "Overlap in this 2D view does not imply overlap in 768-D.",
             fontsize=10, color=MUTED, ha="left", va="top")
    return _save(fig, out / "fig5_pca.png")
