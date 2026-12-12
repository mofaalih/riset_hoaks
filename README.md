# Topic Modeling of Indonesian Hoax Narratives Using IndoBERT and K-Means

Reproducible code for the paper *"Topic Modeling of Indonesian Hoax Narratives Using IndoBERT
and K-Means Clustering"* (GITCOIN). The pipeline embeds 11,777 TurnBackHoax narratives with
Sentence-IndoBERT (`firqaaa/indo-sentence-bert-base`), clusters them with K-Means (K = 2..10,
final K = 7), extracts per-cluster TF-IDF keywords, tests the stability of K = 7, and compares
against a TF-IDF + K-Means baseline.

This repository contains **code only**. The dataset, the embeddings and any dataset text are
not distributed (see [Data and licence](#data-and-licence)).

## Repository layout

```
config.yaml            all paths and parameters (data path, model + revision, seeds, K range, ...)
run_all.py             runs every step in order; embeddings are cached
src/
  common.py            config loading, repo-relative paths, logging
  data.py              load CSV, drop < 3 words, drop_duplicates(clean_text, keep='first'), step counts
  embed.py             Sentence-IndoBERT embeddings (cached) + token counts per document
  cluster.py           K sweep (inertia, full-data Silhouette), final K=7, centroid-nearest docs, PCA
  keywords.py          per-cluster TF-IDF keywords (identical to the original notebook)
  baseline_tfidf.py    TF-IDF + K-Means baseline
  stability.py         K=7 stability: seed sensitivity and 80% subsampling (ARI)
  figures.py           Figures 1-5 (English, 300 dpi)
  report.py            writes outputs/RESULTS.md
  env_info.py          Python / library versions and device
data/README.md         how to obtain the data
outputs/               results.json, RESULTS.md, tables/*.csv, figures/*.png, run_log.txt
```

## How to run (from scratch)

Requirements: Python 3.12, about 3 GB free disk (model ≈ 0.5 GB, PyTorch ≈ 1 GB), internet
access for the first run (to download the model from Hugging Face).

```bash
# 1. Environment (Windows PowerShell shown; on Linux/macOS use .venv/bin/python)
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install --upgrade pip
.venv\Scripts\python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python -m pip install -r requirements.txt

# 2. Data: place tbh_cleaned_v3.csv as described in data/README.md and set data.path in config.yaml

# 3. Run everything
.venv\Scripts\python run_all.py
```

For a CUDA GPU, install the matching CUDA build of `torch==2.9.1` instead of the CPU build;
`config.yaml` (`model.device: auto`) selects the GPU automatically.

`run_all.py` executes, in order: environment info → data cleaning → token counts → embeddings
(saved to `outputs/embeddings/embeddings_indobert.npy` and reused on later runs) → K sweep →
final K = 7 model, PCA, centroid-nearest documents → keywords and matching to the original
clusters → stability → TF-IDF baseline → figures → `results.json` and `RESULTS.md`.
Delete the `.npy` file to force re-encoding.

### Run time (estimates; measured times are written to `outputs/RESULTS.md`)

- Embedding is the slow step. On the development laptop (Intel i7-7500U, 2 cores, 8 GB RAM,
  CPU only) it takes roughly 1 to 1.5 hours, and longer if other heavy programs are open. On a
  CUDA GPU it should take a few minutes (the original run used a Colab Tesla T4).
- Embeddings are checkpointed every 640 documents in `outputs/embeddings/partial/`. If a run is
  interrupted, start `run_all.py` again and it resumes from the last finished chunk.
- The remaining steps (K sweep with full-data Silhouette, 25 stability refits, TF-IDF baseline,
  figures) run on the CPU and take tens of minutes.

### Running on a GPU (for collaborators)

```bash
git clone <this repository> && cd riset-hoaks-code
python -m venv .venv
# Linux/macOS: source .venv/bin/activate      Windows: .venv\Scripts\activate
pip install --upgrade pip
pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu126   # CUDA 12.6 build
pip install -r requirements.txt
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

1. Download `tbh_cleaned_v3.csv` yourself from Kaggle (see `data/README.md`), put it in
   `data/`, and set `data.path: "data/tbh_cleaned_v3.csv"` in `config.yaml`. The CSV is not in
   this repository and must not be committed.
2. Embeddings only: `python run_all.py --embed-only`. This writes
   `outputs/embeddings/embeddings_indobert.npy` (11,777 x 768) and `outputs/embed_info.json`
   (device, versions, encode time, token counts).
3. Full pipeline: `python run_all.py` (reuses the cached embeddings).
4. Check that `outputs/embed_info.json` reports `"device": "cuda"` and
   `"final_documents": 11777`. Share the `.npy` file and `embed_info.json` privately with the
   authors (for example by direct transfer), never through this repository or any public link.
   To use embeddings computed elsewhere, put the `.npy` at `outputs/embeddings/embeddings_indobert.npy`
   and run `python run_all.py`.

Other CUDA builds of torch 2.9.1 are available (`cu128`, `cu130`); pick the one that matches
your driver.

## Settings (kept identical to the original Colab notebook)

| Step | Setting |
|---|---|
| Text | `clean_text`; drop documents with < 3 whitespace-separated words; `drop_duplicates(subset=['clean_text'], keep='first')` |
| Embedding | `SentenceTransformer('firqaaa/indo-sentence-bert-base', revision='af8d649e60fbd85b6e1dee7649a749a83996304f')`, mean pooling (model default), `max_seq_length` = 512 (model default, longer texts truncated), `batch_size=64`, no normalisation |
| K-Means | `KMeans(n_clusters=k, random_state=42, n_init=10)` (k-means++ init), K = 2..10, final K = 7 |
| Evaluation | inertia (WCSS); `silhouette_score` Euclidean on all documents (no sampling); cosine Silhouette also reported for K = 7 |
| Keywords | per cluster `TfidfVectorizer(max_features=15, stop_words=Sastrawi, ngram_range=(1,1))`, ranked by mean TF-IDF |
| PCA | 2 components, `random_state=42` |
| Baseline | `TfidfVectorizer(stop_words=Sastrawi, ngram_range=(1,1), min_df=5, max_df=0.5)` + the same K-Means; top 12 terms per centroid |
| Stability | seeds 0, 1, 7, 123, 2024 vs. seed 42 (ARI); 20 subsamples of 80% (seeds 0..19), ARI on shared documents |

Embeddings computed on a CPU differ from those computed on a GPU at the level of floating-point
rounding, so inertia and Silhouette can differ slightly from the Colab (Tesla T4) values. The
differences are reported in `outputs/RESULTS.md`, not tuned away.

## Outputs

| File | Content |
|---|---|
| `outputs/RESULTS.md` | human-readable report: environment, cleaning counts, tokens, K table vs. Colab, K = 7 metrics, keywords, stability, baseline, comparison with the paper |
| `outputs/results.json` | all numbers in machine-readable form |
| `outputs/tables/*.csv` | K sweeps, cluster sizes, keywords, matching to the Colab clusters, stability, baseline terms (git-ignored by the `*.csv` rule; regenerated by `run_all.py`) |
| `outputs/figures/fig1_length_hist.png` | narrative length distribution |
| `outputs/figures/fig2_k_selection.png` | (a) WCSS vs K, (b) Silhouette vs K |
| `outputs/figures/fig3_cluster_sizes.png` | cluster sizes, K = 7 |
| `outputs/figures/fig4_wordclouds.png` | word cloud per cluster |
| `outputs/figures/fig5_pca.png` | PCA 2D projection |
| `outputs/private/` | **git-ignored**: cluster assignments, centroid-nearest titles, `RESULTS_full.md` with titles |
| `outputs/embeddings/` | **git-ignored**: cached embeddings |

Figures are drawn at print size (single column 3.5 in, double column 7.0 in; Figure 5 at 5.5 in)
with 10 pt text, so they stay legible when placed at those widths.

## Data and licence

Data: M. A. Azis, *Deteksi Berita Hoaks Indo Dataset*, Kaggle,
doi: [10.34740/kaggle/ds/7385679](https://doi.org/10.34740/kaggle/ds/7385679). The original
content belongs to TurnBackHoax.id (MAFINDO). The dataset licence is
"Research and Education Use Only" and does not allow redistribution. For that reason
`.gitignore` excludes `data/`, `*.csv`, `*.npy`, `outputs/embeddings/` and `outputs/private/`,
and the public `RESULTS.md` identifies example documents by URL only.

## Citation

If you use this code, please cite the paper and the dataset:

```bibtex
@article{faalih2026hoax,
  title   = {Topic Modeling of Indonesian Hoax Narratives Using IndoBERT and K-Means Clustering},
  author  = {Faalih, Mohammad and Rahman, Thariq and Wibianto, Egbert Felica and Anggoro, Dimas Aryo},
  journal = {GITCOIN},
  year    = {2026}
}

@misc{azis_deteksi_hoaks,
  author = {Azis, Mochamad Abdul},
  title  = {Deteksi Berita Hoaks Indo Dataset},
  publisher = {Kaggle},
  doi    = {10.34740/kaggle/ds/7385679}
}
```

Volume, issue, pages and DOI of the article will be added after publication.
