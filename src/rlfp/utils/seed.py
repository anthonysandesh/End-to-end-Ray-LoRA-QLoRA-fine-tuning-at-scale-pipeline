"""Deterministic seeding helpers."""

from __future__ import annotations

import os
import random

import numpy as np


def set_seed(seed: int, deterministic_torch: bool = True) -> None:
    """Seed python, numpy, and torch if installed."""

    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        if deterministic_torch:
            torch.use_deterministic_algorithms(True)
    except ImportError:
        # Torch not installed in some environments (e.g., light CI)
        return


def seed_from_config(seed: int | None) -> int:
    """Return a valid seed, defaulting to 42."""

    if seed is None:
        seed = 42
    set_seed(seed)
    return seed
