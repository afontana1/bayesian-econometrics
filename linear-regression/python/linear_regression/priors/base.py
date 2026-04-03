"""Interfaces for prior-specific update strategies."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from ..models import PriorKind, PriorState


class PriorStrategy(ABC):
    """Abstract base class for prior-specific Gibbs state updates."""

    def __init__(self, prior_kind: PriorKind) -> None:
        self.prior_kind = prior_kind

    @abstractmethod
    def initialize(self, p: int, n: int) -> PriorState:
        raise NotImplementedError

    @abstractmethod
    def update(
        self,
        *,
        y: np.ndarray,
        x: np.ndarray,
        beta: np.ndarray,
        sigma2: float,
        state: PriorState,
        rng: np.random.Generator,
    ) -> PriorState:
        raise NotImplementedError

    @property
    @abstractmethod
    def uses_model_indicators(self) -> bool:
        raise NotImplementedError

    def store_beta(self, beta: np.ndarray, state: PriorState) -> np.ndarray:
        if self.uses_model_indicators and state.gamma is not None:
            return beta * state.gamma
        return beta.copy()
