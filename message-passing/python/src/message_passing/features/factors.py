from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..types import Array


@dataclass(slots=True)
class FactorExtractor:
    """Principal-component factor extractor aligned with the MATLAB helper."""

    n_factors: int
    loadings_: Array | None = None

    def fit(self, values: Array) -> "FactorExtractor":
        _, _, right_singular_vectors = np.linalg.svd(values, full_matrices=False)
        self.loadings_ = right_singular_vectors[: self.n_factors].T
        return self

    def transform(self, values: Array) -> Array:
        if self.loadings_ is None:
            raise ValueError("FactorExtractor must be fit before transform.")
        n_features = values.shape[1]
        return values @ (np.sqrt(n_features) * self.loadings_) / n_features

    def fit_transform(self, values: Array) -> Array:
        return self.fit(values).transform(values)
