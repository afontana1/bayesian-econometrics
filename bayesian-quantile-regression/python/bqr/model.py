from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .data_loading import LoadedDataset
from .transforms import apply_stationarity_transform, mlag2, yfcsta


@dataclass(frozen=True)
class BQRConfig:
    nsave: int = 2000
    nburn: int = 2000
    lags: int = 2
    nfore: int = 1
    quantiles: tuple[float, ...] = tuple(np.arange(0.05, 1.0, 0.05))
    beta_prior_scale: float = 9.0
    a0: float = 0.1
    b0: float = 0.1
    seed: int | None = 1234

    @property
    def ntot(self) -> int:
        return self.nsave + self.nburn


@dataclass(frozen=True)
class RegressionData:
    x: np.ndarray
    y: np.ndarray
    feature_names: tuple[str, ...]
    response_name: str
    response_dates: tuple[str, ...]
    transformed_data: np.ndarray
    transformed_dates: tuple[str, ...]


@dataclass(frozen=True)
class BQRResult:
    beta_draws: np.ndarray
    quantiles: np.ndarray
    feature_names: tuple[str, ...]
    response_name: str
    response_dates: tuple[str, ...]
    sigma2_last: np.ndarray
    beta_last: np.ndarray

    @property
    def posterior_mean(self) -> np.ndarray:
        return self.beta_draws.mean(axis=2)


def prepare_regression_data(dataset: LoadedDataset, config: BQRConfig) -> RegressionData:
    all_series = np.column_stack(
        [
            apply_stationarity_transform(dataset.values[:, idx], int(dataset.tcodes[idx]))
            for idx in range(dataset.values.shape[1])
        ]
    )

    response_name = dataset.series_names[0]
    response_tcode = int(dataset.tcodes[0])
    yraw_full = yfcsta(all_series[:, 0], response_tcode, config.nfore)
    yraw_full_lags = all_series[:, 0]
    zraw = all_series[:, 1:]

    if config.nfore > 0:
        end = -config.nfore
        yraw_full = yraw_full[:end]
        yraw_full_lags = yraw_full_lags[:end]
        zraw = zraw[:end]
        dates = dataset.dates[:end]
    else:
        dates = dataset.dates

    ylag = mlag2(yraw_full_lags, config.lags - 1)
    start = max(config.lags - 1, 0)
    base_columns = [
        np.ones(yraw_full_lags[start:].shape[0], dtype=float),
        yraw_full_lags[start:],
    ]
    if ylag.shape[1] > 0:
        base_columns.append(ylag[start:])
    if zraw.shape[1] > 0:
        base_columns.append(zraw[start:])

    x = np.column_stack(base_columns)
    y = yraw_full[start:]

    feature_names = ["const", response_name]
    for lag_idx in range(1, config.lags):
        feature_names.append(f"{response_name}_lag{lag_idx}")
    feature_names.extend(dataset.series_names[1:])

    return RegressionData(
        x=x,
        y=y,
        feature_names=tuple(feature_names),
        response_name=response_name,
        response_dates=dates[start:],
        transformed_data=all_series,
        transformed_dates=dataset.dates,
    )


class BayesianQuantileRegression:
    def __init__(self, config: BQRConfig) -> None:
        self.config = config

    def fit(self, data: RegressionData) -> BQRResult:
        x = np.asarray(data.x, dtype=float)
        y = np.asarray(data.y, dtype=float).reshape(-1)
        t_obs, p = x.shape

        quantiles = np.asarray(self.config.quantiles, dtype=float)
        n_q = quantiles.size

        beta = np.zeros((p, n_q), dtype=float)
        z = np.ones((t_obs, n_q), dtype=float)
        sigma2 = np.zeros(n_q, dtype=float)
        theta = np.zeros(n_q, dtype=float)
        tau_sq = np.zeros(n_q, dtype=float)
        beta_draws = np.zeros((p, n_q, self.config.nsave), dtype=float)

        v_prior_inv = np.eye(p, dtype=float) / self.config.beta_prior_scale
        rng = np.random.default_rng(self.config.seed)

        for irep in range(self.config.ntot):
            for q_idx, quantile in enumerate(quantiles):
                tau_sq[q_idx] = 2.0 / (quantile * (1.0 - quantile))
                theta[q_idx] = (1.0 - 2.0 * quantile) / (quantile * (1.0 - quantile))

                a1 = self.config.a0 + 1.5 * t_obs
                residual = y - x @ beta[:, q_idx] - theta[q_idx] * z[:, q_idx]
                sse = residual**2
                a2 = (
                    self.config.b0
                    + np.sum(sse / (2.0 * z[:, q_idx] * tau_sq[q_idx]))
                    + np.sum(z[:, q_idx])
                )
                sigma2[q_idx] = 1.0 / rng.gamma(shape=a1, scale=1.0 / a2)

                u_diag = 1.0 / (np.sqrt(sigma2[q_idx]) * tau_sq[q_idx] * z[:, q_idx])
                y_tilde = y - theta[q_idx] * z[:, q_idx]
                xsq = x.T * u_diag
                v_beta = np.linalg.inv(xsq @ x + v_prior_inv)
                mu_beta = v_beta @ (xsq @ y_tilde)
                beta[:, q_idx] = mu_beta + np.linalg.cholesky(v_beta).T @ rng.standard_normal(p)

                error_abs = np.abs(y - x @ beta[:, q_idx])
                error_abs = np.maximum(error_abs, 1.0e-12)
                k1 = np.sqrt(theta[q_idx] ** 2 + 2.0 * tau_sq[q_idx]) / error_abs
                k2 = (theta[q_idx] ** 2 + 2.0 * tau_sq[q_idx]) / tau_sq[q_idx]
                z[:, q_idx] = np.maximum(
                    1.0 / draw_inverse_gaussian(k1, k2, rng),
                    1.0e-4,
                )

            if irep >= self.config.nburn:
                beta_draws[:, :, irep - self.config.nburn] = beta

        return BQRResult(
            beta_draws=beta_draws,
            quantiles=quantiles,
            feature_names=data.feature_names,
            response_name=data.response_name,
            response_dates=data.response_dates,
            sigma2_last=sigma2.copy(),
            beta_last=beta.copy(),
        )


def draw_inverse_gaussian(
    mu: np.ndarray | float,
    lam: np.ndarray | float,
    rng: np.random.Generator,
) -> np.ndarray:
    mu_arr = np.asarray(mu, dtype=float)
    lam_arr = np.asarray(lam, dtype=float)
    v0 = rng.standard_normal(mu_arr.shape) ** 2
    x1 = (
        mu_arr
        + (0.5 * mu_arr**2 * v0) / lam_arr
        - (0.5 * mu_arr / lam_arr)
        * np.sqrt(4.0 * mu_arr * lam_arr * v0 + mu_arr**2 * v0**2)
    )
    x2 = (mu_arr**2) / x1
    p1_v0 = mu_arr / (mu_arr + x1)
    accept_first = rng.random(mu_arr.shape) > p1_v0
    return np.where(accept_first, x1, x2)
