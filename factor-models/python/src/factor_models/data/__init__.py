"""Data-loading and synthetic-data helpers."""

from factor_models.data.favar import load_favar_dataset
from factor_models.data.synthetic import generate_dynamic_factor_data, generate_static_factor_data

__all__ = [
    "generate_dynamic_factor_data",
    "generate_static_factor_data",
    "load_favar_dataset",
]
