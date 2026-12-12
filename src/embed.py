"""Sentence-IndoBERT embeddings (cached) and per-document token counts."""
from __future__ import annotations

import time

import numpy as np

from common import rpath


def resolve_device(pref: str) -> str:
    import torch
    if pref == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return pref


def load_model(cfg: dict):
    from sentence_transformers import SentenceTransformer
    m = cfg["model"]
    return SentenceTransformer(m["name"], revision=m["revision"], device=resolve_device(m["device"]))


def token_counts(model, texts: list[str]) -> dict:
    """Token length of each document with the model's tokenizer, without truncation.

    `with_special` includes [CLS] and [SEP], which count toward max_seq_length.
    """
    tok = model.tokenizer
    ids = tok(texts, add_special_tokens=True, truncation=False, verbose=False)["input_ids"]
    with_special = np.array([len(x) for x in ids])
    n_special = len(tok("", add_special_tokens=True)["input_ids"])
    without_special = with_special - n_special
    limit = model.max_seq_length

    def summ(a):
        return {"mean": float(a.mean()), "median": float(np.median(a)), "std": float(a.std(ddof=1)),
                "min": int(a.min()), "max": int(a.max())}

    return {
        "max_seq_length": int(limit),
        "n_special_tokens": int(n_special),
        "with_special": summ(with_special),
        "without_special": summ(without_special),
        "n_over_max_seq_length": int((with_special > limit).sum()),
        "n_over_512_without_special": int((without_special > 512).sum()),
        "pct_over_max_seq_length": float((with_special > limit).mean() * 100),
    }


def get_embeddings(cfg: dict, texts: list[str], model, log) -> tuple[np.ndarray, dict]:
    path = rpath(cfg["paths"]["embeddings"])
    info = {"path": str(path), "model": cfg["model"]["name"], "revision": cfg["model"]["revision"],
            "max_seq_length": int(model.max_seq_length), "device": str(model.device),
            "batch_size": cfg["model"]["batch_size"],
            "normalize_embeddings": cfg["model"]["normalize_embeddings"]}
    if path.exists():
        emb = np.load(path)
        if emb.shape[0] != len(texts):
            raise ValueError(f"Cached embeddings have {emb.shape[0]} rows but corpus has {len(texts)}. "
                             f"Delete {path} to recompute.")
        log.info(f"Loaded cached embeddings {emb.shape} from {path}")
        info.update(cached=True, shape=list(emb.shape))
        return emb, info

    emb, secs = _encode_checkpointed(cfg, texts, model, path, log)
    np.save(path, emb)
    log.info(f"Embeddings {emb.shape} saved to {path} in {secs/60:.1f} min")
    info.update(cached=False, shape=list(emb.shape), encode_seconds=round(secs, 1),
                checkpoint_chunk_batches=cfg["model"].get("checkpoint_batches", 10))
    return emb, info


def _encode_checkpointed(cfg, texts, model, path, log):
    """Encode in resumable chunks.

    SentenceTransformer.encode sorts inputs by descending text length before batching.
    We apply that same ordering to the whole corpus first and cut it into chunks of whole
    batches, so each batch holds (up to ties in length) the same documents as a single
    encode() call would. Each chunk is saved under <embeddings>/partial/ and skipped on
    restart. Rows are put back into corpus order at the end.
    """
    bs = cfg["model"]["batch_size"]
    chunk = bs * cfg["model"].get("checkpoint_batches", 10)
    order = np.argsort([-model._text_length(t) for t in texts])
    pdir = path.parent / "partial"
    pdir.mkdir(parents=True, exist_ok=True)
    n_chunks = (len(texts) + chunk - 1) // chunk
    log.info(f"Encoding {len(texts)} documents on {model.device} (batch_size={bs}), "
             f"{n_chunks} checkpoint chunks of {chunk} ...")
    t0 = time.time()
    parts = []
    for ci in range(n_chunks):
        f = pdir / f"chunk_{ci:03d}_of_{n_chunks:03d}.npy"
        idx = order[ci * chunk:(ci + 1) * chunk]
        if f.exists():
            part = np.load(f)
            if part.shape[0] == len(idx):
                parts.append(part)
                log.info(f"chunk {ci+1}/{n_chunks}: loaded from checkpoint")
                continue
        tc = time.time()
        part = model.encode([texts[i] for i in idx], batch_size=bs, show_progress_bar=False,
                            convert_to_numpy=True,
                            normalize_embeddings=cfg["model"]["normalize_embeddings"])
        np.save(f, part)
        parts.append(part)
        log.info(f"chunk {ci+1}/{n_chunks}: {len(idx)} docs in {time.time()-tc:.0f}s "
                 f"(elapsed {(time.time()-t0)/60:.1f} min)")
    sorted_emb = np.concatenate(parts, axis=0)
    emb = np.empty_like(sorted_emb)
    emb[order] = sorted_emb
    return emb, time.time() - t0
