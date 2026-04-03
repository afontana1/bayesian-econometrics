"""Shared public interfaces."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Generic, TypeVar

ModelInput = TypeVar("ModelInput")
ModelResult = TypeVar("ModelResult")


class Estimator(ABC, Generic[ModelInput, ModelResult]):
    """Abstract estimator interface used by all model classes."""

    @abstractmethod
    def fit(self, data: ModelInput) -> ModelResult:
        """Estimate a model and return posterior draws and summaries."""
