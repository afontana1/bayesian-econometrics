from __future__ import annotations

"""Optional plotting helpers for inspecting DMA outputs."""

from typing import Iterable

import numpy as np

from .dma import DMAResults


def _require_matplotlib():
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise RuntimeError("matplotlib is required for plotting") from exc
    return plt


def variable_inclusion_probability(results: DMAResults, index_variable: int) -> np.ndarray:
    """Sum posterior probabilities over all models containing one variable."""

    matching_models = [idx for idx, model in enumerate(results.model_index) if index_variable in model]
    if not matching_models:
        return np.zeros(results.prob_update.shape[0], dtype=float)
    return results.prob_update[:, matching_models].sum(axis=1)


def plot_variable_probabilities(results: DMAResults, indices: Iterable[int] | None = None) -> None:
    """Plot time-varying inclusion probabilities for selected regressors."""

    plt = _require_matplotlib()
    if indices is None:
        indices = range(len(results.xnames))
    for index_variable in indices:
        probs = variable_inclusion_probability(results, index_variable)
        plt.figure()
        plt.plot(np.arange(len(results.yearlab)), probs, linewidth=2)
        plt.title(f"Time-varying probability of inclusion: {results.xnames[index_variable]}")
        ticks = np.arange(0, len(results.yearlab), 20)
        plt.xticks(ticks, [results.yearlab[idx] for idx in ticks], rotation=45)
        plt.tight_layout()
    plt.show()
