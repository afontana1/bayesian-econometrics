"""Posterior result containers and impulse-response analysis helpers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np


@dataclass(frozen=True)
class TvpVarPosteriorDraws:
    """Stored posterior draws from the Gibbs sampler."""

    beta: np.ndarray
    beta0: np.ndarray
    tau2: np.ndarray
    covariance: np.ndarray
    structural_impact: np.ndarray


@dataclass(frozen=True)
class PosteriorSummary:
    """Posterior means for the main state objects."""

    beta_mean: np.ndarray
    covariance_mean: np.ndarray
    structural_impact_mean: np.ndarray


@dataclass(frozen=True)
class ImpulseResponseDraws:
    """Posterior impulse responses for selected times and shocks."""

    responses: np.ndarray
    time_indices: np.ndarray
    labels: np.ndarray | None
    shock_index: int | None


@dataclass(frozen=True)
class ImpulseResponseSummary:
    """Quantile summary of posterior impulse responses."""

    quantiles: np.ndarray
    levels: np.ndarray
    time_indices: np.ndarray
    labels: np.ndarray | None
    shock_index: int | None


@dataclass(frozen=True)
class TvpVarResult:
    """High-level estimation result returned by the estimator."""

    draws: TvpVarPosteriorDraws
    summary: PosteriorSummary
    labels: np.ndarray | None = None

    @property
    def posterior_beta_mean(self) -> np.ndarray:
        """Convenience alias for the posterior mean coefficient paths."""

        return self.summary.beta_mean

    @property
    def posterior_covariance_mean(self) -> np.ndarray:
        """Convenience alias for the posterior mean covariance paths."""

        return self.summary.covariance_mean

    @property
    def posterior_structural_impact_mean(self) -> np.ndarray:
        """Convenience alias for the posterior mean structural impact paths."""

        return self.summary.structural_impact_mean

    def impulse_response_draws(
        self,
        horizon: int,
        shock_index: int | None = None,
        time_indices: Sequence[int] | None = None,
        time_labels: Sequence[float | int | str] | None = None,
        normalize_shock: bool = False,
    ) -> ImpulseResponseDraws:
        """Compute structural impulse responses from saved posterior draws."""

        if horizon < 1:
            raise ValueError("`horizon` must be at least 1.")

        selected_indices, selected_labels = self._resolve_time_selection(time_indices, time_labels)
        beta_draws = self.draws.beta
        structural_impact = self.draws.structural_impact
        n_coefficients, _, n_draws = beta_draws.shape
        p = structural_impact.shape[0]
        lags = (n_coefficients - p) // (p * p)
        state_dim = p * lags
        responses = np.zeros((selected_indices.size, n_draws, horizon, p, p), dtype=float)
        selector = slice(None) if shock_index is None else shock_index

        for selected_pos, time_index in enumerate(selected_indices):
            for draw_index in range(n_draws):
                companion = self._build_companion_matrix(beta_draws[:, time_index, draw_index], p, lags)
                impact = structural_impact[:, :, time_index, draw_index]
                if normalize_shock:
                    diagonal = np.diag(impact)
                    impact = impact / diagonal[np.newaxis, :]

                transition = np.eye(state_dim, dtype=float)
                selector_matrix = np.zeros((p, state_dim), dtype=float)
                selector_matrix[:, :p] = np.eye(p)
                for step in range(horizon):
                    responses[selected_pos, draw_index, step] = selector_matrix @ transition @ selector_matrix.T @ impact
                    transition = transition @ companion

        responses = responses[..., selector]
        return ImpulseResponseDraws(
            responses=responses,
            time_indices=selected_indices,
            labels=selected_labels,
            shock_index=shock_index,
        )

    def summarize_impulse_responses(
        self,
        horizon: int,
        shock_index: int | None = None,
        time_indices: Sequence[int] | None = None,
        time_labels: Sequence[float | int | str] | None = None,
        quantiles: Sequence[float] = (0.16, 0.5, 0.84),
        normalize_shock: bool = False,
    ) -> ImpulseResponseSummary:
        """Summarize structural impulse responses with posterior quantiles."""

        draws = self.impulse_response_draws(
            horizon=horizon,
            shock_index=shock_index,
            time_indices=time_indices,
            time_labels=time_labels,
            normalize_shock=normalize_shock,
        )
        levels = np.asarray(quantiles, dtype=float)
        summary = np.quantile(draws.responses, levels, axis=1)
        return ImpulseResponseSummary(
            quantiles=summary,
            levels=levels,
            time_indices=draws.time_indices,
            labels=draws.labels,
            shock_index=draws.shock_index,
        )

    def plot_impulse_responses(
        self,
        horizon: int,
        shock_index: int,
        time_indices: Sequence[int] | None = None,
        time_labels: Sequence[float | int | str] | None = None,
        response_indices: Sequence[int] | None = None,
        quantiles: Sequence[float] = (0.16, 0.5, 0.84),
        normalize_shock: bool = False,
    ):
        """Plot posterior impulse responses for one structural shock."""

        try:
            import matplotlib.pyplot as plt
        except Exception as exc:  # pragma: no cover - optional dependency
            raise ImportError("matplotlib is required for impulse-response plotting.") from exc

        summary = self.summarize_impulse_responses(
            horizon=horizon,
            shock_index=shock_index,
            time_indices=time_indices,
            time_labels=time_labels,
            quantiles=quantiles,
            normalize_shock=normalize_shock,
        )
        if len(quantiles) < 3:
            raise ValueError("At least three quantiles are required for plotting.")

        n_times = summary.time_indices.size
        n_series = summary.quantiles.shape[3]
        selected_responses = np.arange(n_series) if response_indices is None else np.asarray(response_indices, dtype=int)
        periods = np.arange(1, horizon + 1)
        fig, axes = plt.subplots(
            n_times,
            selected_responses.size,
            figsize=(4.0 * selected_responses.size, 3.0 * n_times),
            squeeze=False,
            sharex=True,
        )

        lower = summary.quantiles[0]
        median = summary.quantiles[len(quantiles) // 2]
        upper = summary.quantiles[-1]
        for row, time_index in enumerate(summary.time_indices):
            if summary.labels is None:
                row_label = f"t={time_index}"
            else:
                row_label = f"{summary.labels[row]}"
            for col, response_index in enumerate(selected_responses):
                axis = axes[row, col]
                axis.fill_between(periods, lower[row, :, response_index], upper[row, :, response_index], alpha=0.25)
                axis.plot(periods, median[row, :, response_index], linewidth=1.75)
                axis.axhline(0.0, color="black", linewidth=0.8, alpha=0.6)
                axis.set_title(f"{row_label}, y{response_index + 1} to shock {shock_index + 1}")
                axis.set_xlim(1, horizon)

        fig.tight_layout()
        return fig

    def _resolve_time_selection(
        self,
        time_indices: Sequence[int] | None,
        time_labels: Sequence[float | int | str] | None,
    ) -> tuple[np.ndarray, np.ndarray | None]:
        """Resolve user-specified time selectors to zero-based posterior indices."""

        if time_indices is not None and time_labels is not None:
            raise ValueError("Pass either `time_indices` or `time_labels`, not both.")

        n_time = self.draws.beta.shape[1]
        if time_indices is not None:
            indices = np.asarray(time_indices, dtype=int)
            if np.any(indices < 0) or np.any(indices >= n_time):
                raise IndexError("`time_indices` contains values outside the saved posterior range.")
            labels = None if self.labels is None else np.asarray(self.labels)[indices]
            return indices, labels

        if time_labels is not None:
            if self.labels is None:
                raise ValueError("This result has no labels, so `time_labels` cannot be resolved.")
            labels_array = np.asarray(self.labels)
            resolved: list[int] = []
            resolved_labels: list[float | int | str] = []
            for item in time_labels:
                matches = np.where(np.isclose(labels_array.astype(float), float(item)))[0]
                if matches.size == 0:
                    raise KeyError(f"Could not find label {item!r} in the saved posterior labels.")
                resolved.append(int(matches[0]))
                resolved_labels.append(labels_array[matches[0]])
            return np.asarray(resolved, dtype=int), np.asarray(resolved_labels)

        indices = np.arange(n_time, dtype=int)
        labels = None if self.labels is None else np.asarray(self.labels)
        return indices, labels

    @staticmethod
    def _build_companion_matrix(beta_vector: np.ndarray, n_series: int, lags: int) -> np.ndarray:
        """Build the VAR companion matrix from one time-specific coefficient vector."""

        state_dim = n_series * lags
        companion = np.zeros((state_dim, state_dim), dtype=float)
        offset = n_series
        for lag in range(lags):
            block = beta_vector[offset + lag * n_series * n_series : offset + (lag + 1) * n_series * n_series]
            companion[:n_series, lag * n_series : (lag + 1) * n_series] = block.reshape(n_series, n_series)
        if lags > 1:
            companion[n_series:, :-n_series] = np.eye(n_series * (lags - 1), dtype=float)
        return companion
