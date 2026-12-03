"""Configuration loading, path resolution and seeding."""
from __future__ import annotations

import random
from pathlib import Path
from typing import Any

import numpy as np
import yaml

# src/annotool/config.py -> parents[2] is the phase folder root (contains configs/, data/, ...)
ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "configs" / "default.yaml"


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Load a YAML config (defaults to configs/default.yaml)."""
    cfg_path = Path(path) if path else DEFAULT_CONFIG
    with open(cfg_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def path_of(cfg: dict[str, Any], key: str) -> Path:
    """Resolve cfg['paths'][key] against the project root."""
    p = Path(cfg["paths"][key])
    return p if p.is_absolute() else ROOT / p


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
    except ImportError:
        pass
