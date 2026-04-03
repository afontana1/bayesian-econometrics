from __future__ import annotations

import numpy as np


def resolve_rng(seed: int | None = None, rng: np.random.Generator | None = None) -> np.random.Generator:
    if rng is not None:
        return rng
    return np.random.default_rng(seed)
