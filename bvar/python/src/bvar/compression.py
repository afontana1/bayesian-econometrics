"""Random projection utilities used by compressed VAR models."""

from __future__ import annotations

import numpy as np


def gaussian_random_projection(output_dim: int, input_dim: int, rng: np.random.Generator) -> np.ndarray:
    """Create a dense Gaussian random projection matrix."""

    return rng.normal(loc=0.0, scale=1.0 / np.sqrt(output_dim), size=(output_dim, input_dim))


def sparse_sign_projection(output_dim: int, input_dim: int, rng: np.random.Generator, density: float = 0.1) -> np.ndarray:
    """Create a simple sparse random sign projection matrix."""

    phi = np.zeros((output_dim, input_dim), dtype=float)
    mask = rng.random((output_dim, input_dim)) < density
    phi[mask] = rng.choice([-1.0, 1.0], size=mask.sum()) / np.sqrt(max(density * output_dim, 1.0))
    return phi


def make_projection(output_dim: int, input_dim: int, projection_type: int, rng: np.random.Generator) -> np.ndarray:
    """Generate one of the random projection types used by compressed VARs."""

    if projection_type == 1:
        return gaussian_random_projection(output_dim, input_dim, rng)
    if projection_type in {2, 3, 6}:
        return sparse_sign_projection(output_dim, input_dim, rng)
    raise ValueError(f"Unsupported projection type: {projection_type}")
