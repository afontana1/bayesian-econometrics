"""Model-index construction for the hyperparameter grid search."""

from __future__ import annotations

import itertools

import numpy as np


def construct_model_index(gamma: list[np.ndarray]) -> np.ndarray:
    """Enumerate every hyperparameter combination as rows of one array."""
    product = itertools.product(*gamma)
    return np.asarray(list(product), dtype=float)
