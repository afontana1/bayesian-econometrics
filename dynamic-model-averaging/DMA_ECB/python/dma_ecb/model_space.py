from __future__ import annotations

"""Enumeration of the model combinations considered by DMA."""

from itertools import combinations

from .types import ModelSpace, PreparedData


def build_model_space(data: PreparedData, apply_dma: int, intercept: int, plag: int) -> ModelSpace:
    """Build the restricted and full model index sets.

    The MATLAB code loops over every subset of the restricted regressor
    block `z_t`. This function reproduces that enumeration and also maps
    each restricted subset into full regressor positions for reporting.
    """

    n = data.z_t.shape[1]
    index_z_t: list[tuple[int, ...]] = [tuple()]
    for choose in range(1, n + 1):
        index_z_t.extend(tuple(combo) for combo in combinations(range(n), choose))

    k = 2**n
    if len(index_z_t) != k:
        raise RuntimeError("Model-space size mismatch")

    index: list[tuple[int, ...]] = []
    if apply_dma == 1:
        for restricted in index_z_t:
            if intercept == 1:
                unrestricted = tuple(range(plag + 1))
                index.append(unrestricted + tuple(idx + plag + 1 for idx in restricted))
            else:
                unrestricted = tuple(range(plag))
                index.append(unrestricted + tuple(idx + plag for idx in restricted))
    elif apply_dma == 2:
        for restricted in index_z_t:
            if intercept == 1:
                index.append((0,) + tuple(idx + 1 for idx in restricted))
            else:
                index.append(restricted)
    elif apply_dma == 3:
        index = index_z_t.copy()
    else:
        raise ValueError(f"Unsupported apply_dma: {apply_dma}")

    return ModelSpace(k=k, index_z_t=index_z_t, index=index)
