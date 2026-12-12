"""Load the TurnBackHoax subset and apply the notebook's additional cleaning (Step 6).

The Kaggle file is already preprocessed (clean_text). This module only:
  1. drops rows with missing clean_text,
  2. drops documents with fewer than `min_words` whitespace-separated words,
  3. drop_duplicates(subset=[clean_text], keep='first'),
and records the count after each step.
"""
from __future__ import annotations

import pandas as pd

from common import rpath


def load_corpus(cfg: dict) -> tuple[pd.DataFrame, dict]:
    dcfg = cfg["data"]
    path = rpath(dcfg["path"])
    if not path.exists():
        raise FileNotFoundError(
            f"Data file not found: {path}\nDownload tbh_cleaned_v3.csv from Kaggle "
            "(see data/README.md) and set data.path in config.yaml."
        )
    col = dcfg["text_column"]
    df = pd.read_csv(path)
    counts = {"raw_rows": len(df), "raw_columns": list(df.columns)}

    # Same as the notebook: word count on str(clean_text), split on whitespace.
    df["jumlah_kata"] = df[col].astype(str).apply(lambda x: len(x.split()))

    n0 = len(df)
    df = df.dropna(subset=[col])
    counts["dropped_missing_text"] = n0 - len(df)

    n1 = len(df)
    df = df[df["jumlah_kata"] >= dcfg["min_words"]]
    counts["dropped_short"] = n1 - len(df)

    dup_mask = df.duplicated(subset=[col], keep=False)
    counts["duplicate_rows_incl_first"] = int(dup_mask.sum())
    counts["duplicate_groups"] = int(df.loc[dup_mask, col].nunique())

    n2 = len(df)
    df = df.drop_duplicates(subset=[col], keep="first").reset_index(drop=True)
    counts["dropped_duplicates"] = n2 - len(df)
    counts["final_documents"] = len(df)
    counts["total_dropped"] = counts["raw_rows"] - len(df)

    wc = df["jumlah_kata"]
    counts["words"] = {
        "mean": float(wc.mean()), "std": float(wc.std()), "min": int(wc.min()),
        "median": float(wc.median()), "max": int(wc.max()),
    }
    return df, counts
