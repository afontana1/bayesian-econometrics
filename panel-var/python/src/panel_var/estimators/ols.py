from __future__ import annotations

"""Baseline OLS estimator for stacked panel VAR systems."""

from ..config import GibbsSamplingConfig, PanelVARSpec
from ..core.linear_algebra import stable_inverse
from ..results import EstimationDiagnostics, EstimationResult
from .base import GibbsEstimatorSupport


class OLSPanelVAREstimator(GibbsEstimatorSupport):
    """Estimate a panel VAR by ordinary least squares in stacked SUR form."""

    def __init__(self, spec: PanelVARSpec):
        super().__init__(spec=spec, sampling=GibbsSamplingConfig(saved_draws=1, burn_in=0))

    def fit(self, y):
        """Fit the OLS benchmark model and return a single-draw result object."""
        data = self.prepare(y)
        alpha_ols = stable_inverse(data.x.T @ data.x) @ (data.x.T @ data.y_vec)
        alpha_matrix = stable_inverse(data.x_original.T @ data.x_original) @ (data.x_original.T @ data.y_matrix)
        sse = (data.y_matrix - data.x_original @ alpha_matrix).T @ (data.y_matrix - data.x_original @ alpha_matrix)
        sigma_ols = sse / (data.t - (data.coefficients_per_equation - 1))
        return EstimationResult(
            coefficient_draws=alpha_ols[None, :],
            sigma_draws=sigma_ols[None, :, :],
            posterior_mean=alpha_ols,
            sigma_ols=sigma_ols,
            diagnostics=EstimationDiagnostics(metadata={"estimator": "OLS"}),
        )
