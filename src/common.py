"""Shared helpers: config loading, repo-relative paths, logging, JSON output."""
from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]


def load_config(path: Path | None = None) -> dict:
    path = path or ROOT / "config.yaml"
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def rpath(p: str | Path) -> Path:
    """Resolve a path from config.yaml relative to the repository root."""
    p = Path(p)
    return p if p.is_absolute() else (ROOT / p).resolve()


def ensure_dirs(cfg: dict) -> None:
    for key in ("outputs", "tables", "figures", "private"):
        rpath(cfg["paths"][key]).mkdir(parents=True, exist_ok=True)
    rpath(cfg["paths"]["embeddings"]).parent.mkdir(parents=True, exist_ok=True)


def get_logger(log_file: Path | None = None) -> logging.Logger:
    log = logging.getLogger("hoax")
    if log.handlers:
        return log
    log.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s | %(message)s", "%H:%M:%S")
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    log.addHandler(sh)
    if log_file is not None:
        fh = logging.FileHandler(log_file, mode="w", encoding="utf-8")
        fh.setFormatter(fmt)
        log.addHandler(fh)
    return log


def _to_builtin(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(f"not JSON serializable: {type(o)}")


def save_json(obj, path: Path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, default=_to_builtin)
