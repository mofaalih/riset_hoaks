"""Python / library versions and compute device."""
from __future__ import annotations

import platform
import sys
from importlib.metadata import PackageNotFoundError, version

PACKAGES = ["torch", "sentence-transformers", "transformers", "tokenizers", "huggingface_hub",
            "scikit-learn", "scipy", "numpy", "pandas", "matplotlib", "wordcloud", "Sastrawi",
            "PyYAML"]


def env_info() -> dict:
    vers = {}
    for p in PACKAGES:
        try:
            vers[p] = version(p)
        except PackageNotFoundError:
            vers[p] = "not installed"
    import torch
    cuda = torch.cuda.is_available()
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "processor": platform.processor(),
        "device": "cuda" if cuda else "cpu",
        "gpu_name": torch.cuda.get_device_name(0) if cuda else None,
        "torch_num_threads": torch.get_num_threads(),
        "packages": vers,
    }


if __name__ == "__main__":
    import json
    print(json.dumps(env_info(), indent=2))
