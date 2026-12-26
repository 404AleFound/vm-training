"""Utilities shared across experiments."""

import random
from collections.abc import Hashable, Iterable

import numpy as np
import torch

__all__ = ["has_duplicates", "set_seed"]


def set_seed(seed: int) -> None:
    """Seed the Python, NumPy and PyTorch random number generators."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def has_duplicates(values: Iterable[Hashable]) -> bool:
    """Stop at the first repeated value."""
    seen = set()
    for value in values:
        if value in seen:
            return True
        seen.add(value)
    return False
