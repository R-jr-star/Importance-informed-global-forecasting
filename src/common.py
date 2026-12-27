from __future__ import annotations

import hashlib
import json
import os
import platform
import random
from pathlib import Path

import numpy as np


def json_safe(value):
    """Convert NumPy and Path values to JSON types; encode NaN/inf as null."""
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())
    if isinstance(value, np.generic):
        return json_safe(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, Path):
        return str(value)
    return value


def save_json(path, value):
    """Write a temporary file before replacement to avoid partial results."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(json_safe(value), ensure_ascii=False, indent=2,
                              allow_nan=False), encoding="utf-8")
    os.replace(tmp, path)


def load_json(path):
    """Read a configuration or result as UTF-8 JSON."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def config_id(config):
    """Return a short config hash; source changes must be tracked separately."""
    return hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:12]


def seed_everything(seed):
    """Seed Python, NumPy, and PyTorch; bitwise reproducibility is not guaranteed."""
    random.seed(seed)
    np.random.seed(seed)
    import torch
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def environment():
    """Record software versions for comparison across environments."""
    import importlib.metadata
    versions = {}
    for name in ("numpy", "pandas", "scipy", "torch", "matplotlib"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return {"python": platform.python_version(), "platform": platform.platform(),
            "versions": versions}


def save_npz(path, **arrays):
    """Atomically save compressed arrays, avoiding NumPy's automatic extension."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    with tmp.open("wb") as handle:
        np.savez_compressed(handle, **arrays)
    os.replace(tmp, path)
