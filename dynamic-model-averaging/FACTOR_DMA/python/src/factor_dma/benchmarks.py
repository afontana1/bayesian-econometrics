"""Ports of the benchmark forecasting models.

These functions are Python equivalents of the alternative MATLAB scripts
used alongside the DMA exercises:

- recursive comparison forecasts
- recursive OLS AR
- TVP-AR
- unobserved components with stochastic volatility
- structural breaks / regime switching

They share the same data-loading and transformation layer as the DMA port.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .bayes import (
    SV_MIXTURE_MEANS,
    SV_MIXTURE_VARS,
    carter_kohn,
    carter_kohn_univ,
    sample_sv_mixture_indicators,
    wishart,
)
from .data import load_root_dataset
from .dma import ROOT_BLOCKS, _build_factor_matrix
from .stats import ForecastSummary, kernel_predictive_likelihood, normal_pdf
from .transforms import mlag2, yfcsta


@dataclass(slots=True)
class BenchmarkResult:
    """Standard result wrapper for benchmark model runs."""

    forecast_draws: np.ndarray
    median_forecast: np.ndarray
    actual: np.ndarray
    summary: ForecastSummary


def _uk_target_series(target: str, horizon: int) -> tuple[np.ndarray, np.ndarray, list[str]]:
    dataset = load_root_dataset()
    index = 67 if target.lower() == "iop" else 115
    yraw_full = yfcsta(dataset.uk_data[:, index], 5, horizon).reshape(-1)
    yraw_full = yraw_full[:-horizon]
    yraw_lags = dataset.uk_data[:, index]
    return yraw_full, yraw_lags, dataset.yearlab


def run_competing_forecasts(target: str = "iop", horizon: int = 1, date: str = "1995.M12", lamda: float = 0.93) -> dict[str, np.ndarray]:
    """Port of ``matlab/competing_forecasts.m``.

    This runner compares a single TVP regression against recursive OLS and
    a random walk benchmark using the factor predictors.
    """

    dataset = load_root_dataset()
    dep_var = 67 if target.lower() == "iop" else 115
    xraw = dataset.uk_data.copy()
    std = np.std(xraw, axis=0, ddof=0)
    std[std == 0.0] = 1.0
    xraw = xraw / std
    yraw_full = yfcsta(xraw[:, dep_var], 5, horizon).reshape(-1)
    yraw_lags = dataset.uk_data[:, dep_var].copy()
    y = yraw_full[:-horizon]
    yraw_lags = yraw_lags[:-horizon]
    xraw = xraw[:-horizon, :]
    t0 = dataset.yearlab.index(date) + 1
    x, _ = _build_factor_matrix(xraw, t0, ROOT_BLOCKS)
    plag = 1
    hlag = 1
    lags = max(plag, hlag)
    xlag = mlag2(x, hlag)[lags:t0, :]
    z_t = np.hstack((x[lags:t0, :], xlag))
    z_const = np.hstack((np.ones((t0 - lags, 1)), yraw_lags[: t0 - lags].reshape(-1, 1)))
    x_t = np.hstack((z_const, z_t))
    y_t = y[lags:]
    t = y_t.shape[0]
    m = x_t.shape[1]

    theta_0_prmean = np.zeros((m, 1))
    theta_0_prvar = 100 * np.eye(m)
    y_pred = np.zeros(t)
    y_ols_full = np.zeros(t)
    y_ols_ar = np.zeros(t)
    y_rw = np.zeros(t)
    theta_update = np.zeros((m, t))
    s_t = np.zeros((m, m, t))
    v_t = np.zeros(t)
    log_pl = np.zeros(t)

    for irep in range(t):
        if irep == 0:
            theta_pred = theta_0_prmean
            r_t = (1 / lamda) * theta_0_prvar
        else:
            theta_pred = theta_update[:, [irep - 1]]
            r_t = (1 / lamda) * s_t[:, :, irep - 1]
        y_pred[irep] = float(x_t[irep, :] @ theta_pred[:, 0])
        err = float(y_t[irep] - x_t[irep, :] @ theta_pred[:, 0])
        xrx = float(x_t[irep, :] @ r_t @ x_t[irep, :].T)
        if irep < 20:
            a_t = (err**2 - xrx) / (irep + 1)
            v_t[irep] = a_t if a_t > 0 else (0.01 if irep == 0 else v_t[irep - 1])
        else:
            a_t = np.mean((y_t[irep - 19 : irep + 1] - y_pred[irep - 19 : irep + 1]) ** 2)
            v_t[irep] = a_t if a_t > 0 else v_t[irep - 1]
        inv_term = 1.0 / (v_t[irep] + xrx)
        theta_update[:, [irep]] = theta_pred + (r_t @ x_t[irep, :].reshape(-1, 1)) * inv_term * err
        s_t[:, :, irep] = r_t - np.outer(r_t @ x_t[irep, :], x_t[irep, :] @ r_t) * inv_term
        if irep == 0:
            y_rw[irep] = yraw_lags[irep]
        else:
            beta_full = np.linalg.lstsq(x_t[:irep, :], y_t[:irep], rcond=None)[0]
            beta_ar = np.linalg.lstsq(x_t[:irep, :2], y_t[:irep], rcond=None)[0]
            y_ols_full[irep] = float(x_t[irep - 1, :] @ beta_full)
            y_ols_ar[irep] = float(x_t[irep - 1, :2] @ beta_ar)
            y_rw[irep] = yraw_lags[irep]
        variance = v_t[irep] + xrx
        log_pl[irep] = np.log(normal_pdf(float(y_t[irep]), y_pred[irep], variance))
    return {
        "y_actual": y_t,
        "dma": y_pred,
        "ols_full": y_ols_full,
        "ols_ar": y_ols_ar,
        "random_walk": y_rw,
        "log_pl": log_pl,
    }


def run_ols_recursive(target: str = "iop", horizon: int = 1, lags: int = 2, forecast_replications: int = 10_000, rng: np.random.Generator | None = None) -> BenchmarkResult:
    """Recursive OLS AR benchmark aligned to the data available in this repo."""

    rng = rng or np.random.default_rng()
    yraw_full, yraw_lags, _ = _uk_target_series(target, horizon)
    yraw = yraw_full[:-1]
    yraw_f = yraw_full[-1:]
    z = np.hstack((np.ones((yraw.shape[0] - lags, 1)), mlag2(yraw_lags.reshape(-1, 1), lags)[lags : yraw.shape[0], :]))
    y = yraw[lags:]
    beta_hat = np.linalg.lstsq(z, y, rcond=None)[0]
    resid = y - z @ beta_hat
    sigma_hat = float((resid.T @ resid) / max(y.shape[0] - z.shape[1] - 1, 1))
    x_fore = np.concatenate(([1.0], yraw_lags[yraw.shape[0] - lags : yraw.shape[0]][::-1]))
    draws = np.zeros((forecast_replications, 1))
    cov = sigma_hat * np.linalg.inv(z.T @ z)
    for i in range(forecast_replications):
        beta_draw = beta_hat + rng.multivariate_normal(np.zeros(beta_hat.shape[0]), cov)
        draws[i, 0] = x_fore @ beta_draw + math.sqrt(max(sigma_hat, 1e-12)) * rng.standard_normal()
    median = np.median(draws, axis=0)
    summary = ForecastSummary(
        msfe=(median - yraw_f) ** 2,
        mafe=np.abs(median - yraw_f),
        log_predictive_likelihood=np.array([kernel_predictive_likelihood(float(yraw_f[0]), draws[:, 0])]),
    )
    return BenchmarkResult(forecast_draws=draws, median_forecast=median, actual=yraw_f, summary=summary)


def run_tvp_ar(target: str = "cpi", horizon: int = 12, nrep: int = 1500, nburn: int = 800, lags: int = 1, nforerep: int = 2, rng: np.random.Generator | None = None) -> BenchmarkResult:
    """Port of the TVP-AR benchmark.

    The implementation follows the MATLAB Gibbs sampler structure closely
    but is organized as a callable Python function.
    """

    rng = rng or np.random.default_rng()
    yraw_full, _, _ = _uk_target_series(target, horizon)
    sample = yraw_full.shape[0] - 2
    yraw = yraw_full[: sample + 1]
    yraw_f = yraw_full[sample + 1 : sample + 2]
    z = np.hstack((np.ones((yraw.shape[0] - lags, 1)), mlag2(yraw.reshape(-1, 1), lags)[lags:, :]))
    y = yraw[lags:].reshape(1, -1)
    t = y.shape[1]
    m = z.shape[1]
    beta_hat = np.linalg.lstsq(z, y.T, rcond=None)[0]
    sigma_hat = float(((y.T - z @ beta_hat).T @ (y.T - z @ beta_hat)) / max(t - m - 1, 1))
    b0 = beta_hat.reshape(-1)
    vb0 = 4 * sigma_hat * np.linalg.inv(z.T @ z)
    qdraw = 0.01 * np.eye(m)
    wdraw = 0.01
    btdraw = np.zeros((m, t))
    sigtdraw = 0.1 * np.ones((1, t))
    sigts = np.ones((t, 1))
    statedraw_s = 5 * np.ones((t, 1), dtype=int)
    zs = np.ones((t, 1))
    forecast_draws = []
    for irep in range(nrep + nburn):
        btdraw, _ = carter_kohn(y, z, sigts, qdraw, m, 1, t, b0, vb0, rng=rng)
        btemp = btdraw[:, 1:].T - btdraw[:, :-1].T
        sse = sum(np.outer(row, row) for row in btemp)
        qinv = np.linalg.inv(sse + (0.01**2) * (1 + m) * sigma_hat * np.linalg.inv(z.T @ z))
        qdraw = np.linalg.inv(wishart(qinv, t + 1 + m, rng=rng))
        y2 = np.array([(y[:, i] - z[i, :] @ btdraw[:, i]) ** 2 for i in range(t)]).reshape(-1)
        yss = np.log(y2 + 1e-6)
        vart = np.array([SV_MIXTURE_VARS[state - 1] for state in statedraw_s[:, 0]]).reshape(-1, 1)
        yss1 = np.array([yss[i] - SV_MIXTURE_MEANS[statedraw_s[i, 0] - 1] + 1.2704 for i in range(t)]).reshape(1, -1)
        sigtdraw, _ = carter_kohn(yss1, 2 * zs, vart, np.array([[wdraw]]), 1, 1, t, np.array([sigma_hat / 4]), np.array([[1.0]]), rng=rng)
        statedraw_s = sample_sv_mixture_indicators(yss.reshape(-1, 1), sigtdraw.T, rng=rng)
        sigts = np.exp(sigtdraw.T)
        sigttemp = sigtdraw[:, 1:].T - sigtdraw[:, :-1].T
        wdraw = 1.0 / wishart(np.array([[1.0 / (np.sum(sigttemp**2) + 2 * (0.01**2))]]), t + 2, rng=rng)[0, 0]
        if irep >= nburn:
            y_fore = np.zeros((nforerep, 1))
            for forep in range(nforerep):
                betas_fore = np.vstack((btdraw[:, -1], np.zeros((1, m))))
                sigma2_fore = np.array([sigts[-1, 0], 0.0])
                betas_fore[1, :] = betas_fore[0, :] + rng.multivariate_normal(np.zeros(m), qdraw)
                if abs(betas_fore[1, 1]) >= 1.0:
                    betas_fore[1, 1] = betas_fore[0, 1]
                sigma2_fore[1] = np.exp(np.log(sigma2_fore[0]) + math.sqrt(wdraw) * rng.standard_normal())
                x_fore = np.array([1.0, y[0, -1]])
                y_fore[forep, 0] = x_fore @ betas_fore[1, :] + math.sqrt(sigma2_fore[1]) * rng.standard_normal()
            forecast_draws.append(y_fore)
    draws = np.vstack(forecast_draws)
    median = np.median(draws, axis=0)
    summary = ForecastSummary(
        msfe=(median - yraw_f[:1]) ** 2,
        mafe=np.abs(median - yraw_f[:1]),
        log_predictive_likelihood=np.array([kernel_predictive_likelihood(float(yraw_f[0]), draws[:, 0])]),
    )
    return BenchmarkResult(forecast_draws=draws, median_forecast=median, actual=yraw_f[:1], summary=summary)


def run_uc_sv(target: str = "cpi", horizon: int = 12, nrep: int = 1000, nburn: int = 500, lags: int = 0, nforerep: int = 5, rng: np.random.Generator | None = None) -> BenchmarkResult:
    """Port of the unobserved components stochastic-volatility model."""

    rng = rng or np.random.default_rng()
    yraw_full, _, _ = _uk_target_series(target, horizon)
    sample = yraw_full.shape[0] - 2
    yraw = yraw_full[: sample + 1]
    yraw_f = yraw_full[sample + 1 : sample + 2]
    z = np.ones((yraw.shape[0] - lags, 1)) if lags == 0 else np.hstack((np.ones((yraw.shape[0] - lags, 1)), mlag2(yraw.reshape(-1, 1), lags)[lags:, :]))
    y = yraw[lags:].reshape(1, -1)
    t = y.shape[1]
    m = z.shape[1]
    qdraw = 0.01 * np.eye(m)
    wdraw = 0.01
    btdraw = np.zeros((m, t))
    htdraw = 0.1 * np.ones((m, t - 1))
    sigtdraw = 0.1 * np.ones((1, t))
    sigth = np.ones((t - 1, m))
    sigts = np.ones((t, 1))
    statedraw_h = 5 * np.ones((t - 1, m), dtype=int)
    statedraw_s = 5 * np.ones((t, 1), dtype=int)
    zh = np.kron(np.ones((t, 1)), np.eye(m))
    zs = np.ones((t, 1))
    forecast_draws = []
    for irep in range(nrep + nburn):
        btdraw, _ = carter_kohn_univ(y, z, sigts, sigth, m, t, np.array([0.1 * np.mean(y)]), 1e-4 * np.eye(m), rng=rng)
        btemp = btdraw[:, 1:].T - btdraw[:, :-1].T
        bss = np.log(btemp**2 + 1e-6)
        vart_h = np.zeros((m * (t - 1), m))
        bss1 = np.zeros((t - 1, m))
        for i in range(t - 1):
            for j in range(m):
                vart_h[i * m + j, j] = SV_MIXTURE_VARS[statedraw_h[i, j] - 1]
                bss1[i, j] = bss[i, j] - SV_MIXTURE_MEANS[statedraw_h[i, j] - 1] + 1.2704
        htdraw, _ = carter_kohn(bss1.T, 2 * zh, vart_h, qdraw, m, m, t - 1, 0.01 * np.ones(m), np.eye(m), rng=rng)
        statedraw_h = sample_sv_mixture_indicators(bss, htdraw.T, rng=rng)
        sigth = np.exp(htdraw.T)
        htemp = htdraw[:, 1:].T - htdraw[:, :-1].T
        sse = sum(np.outer(row, row) for row in htemp)
        qdraw = np.linalg.inv(wishart(np.linalg.inv(sse + (0.1**2) * (1 + m) * 1e-4 * np.eye(m)), t + 1 + m, rng=rng))
        y2 = np.array([(y[:, i] - z[i, :] @ btdraw[:, i]) ** 2 for i in range(t)]).reshape(-1)
        yss = np.log(y2 + 1e-6)
        vart = np.array([SV_MIXTURE_VARS[state - 1] for state in statedraw_s[:, 0]]).reshape(-1, 1)
        yss1 = np.array([yss[i] - SV_MIXTURE_MEANS[statedraw_s[i, 0] - 1] + 1.2704 for i in range(t)]).reshape(1, -1)
        sigtdraw, _ = carter_kohn(yss1, 2 * zs, vart, np.array([[wdraw]]), 1, 1, t, np.array([1e-4]), np.array([[1.0]]), rng=rng)
        statedraw_s = sample_sv_mixture_indicators(yss.reshape(-1, 1), sigtdraw.T, rng=rng)
        sigts = np.exp(sigtdraw.T)
        sigttemp = sigtdraw[:, 1:].T - sigtdraw[:, :-1].T
        scale = 0.5 * np.sum(sigttemp**2) + 2 * (0.01**2)
        wdraw = 1.0 / rng.gamma(2 + 0.5 * t, 1.0 / scale)
        if irep >= nburn:
            y_fore = np.zeros((nforerep, 1))
            for forep in range(nforerep):
                betas_fore = np.vstack((btdraw[:, -1], np.zeros((1, m))))
                sigma2_fore = np.array([sigts[-1, 0], 0.0])
                h_old = htdraw[0, -1]
                h_new = h_old + rng.standard_normal() * math.sqrt(max(qdraw[0, 0], 1e-12))
                betas_fore[1, :] = betas_fore[0, :] + rng.standard_normal(m) * math.sqrt(math.exp(h_new))
                sigma2_fore[1] = np.exp(np.log(sigma2_fore[0]) + math.sqrt(wdraw) * rng.standard_normal())
                y_fore[forep, 0] = betas_fore[1, 0] + math.sqrt(sigma2_fore[1]) * rng.standard_normal()
            forecast_draws.append(y_fore)
    draws = np.vstack(forecast_draws)
    median = np.median(draws, axis=0)
    summary = ForecastSummary(
        msfe=(median - yraw_f[:1]) ** 2,
        mafe=np.abs(median - yraw_f[:1]),
        log_predictive_likelihood=np.array([kernel_predictive_likelihood(float(yraw_f[0]), draws[:, 0])]),
    )
    return BenchmarkResult(forecast_draws=draws, median_forecast=median, actual=yraw_f[:1], summary=summary)


def _draw_regime_density(y: float, x: np.ndarray, beta: np.ndarray, sigma2: np.ndarray, m_breaks: int) -> np.ndarray:
    k = x.shape[0]
    out = np.zeros(m_breaks + 1)
    for i in range(m_breaks + 1):
        out[i] = normal_pdf(y, float(x @ beta[i * k : (i + 1) * k]), float(sigma2[i]))
    return out


def _discrete_draw(pst: np.ndarray, rng: np.random.Generator) -> int:
    states = np.arange(1, pst.shape[0] + 1)
    return int(rng.choice(states, p=pst / np.sum(pst)))


def _draw_states(y: np.ndarray, x: np.ndarray, m_breaks: int, betas: np.ndarray, sigma2: np.ndarray, p: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, float]:
    n = x.shape[0]
    pst_n = np.zeros((m_breaks + 1, n))
    s_n = np.zeros(n, dtype=int)
    pst_ytl = np.zeros((m_breaks + 1, n))
    pst_yt = np.zeros((m_breaks + 1, n))
    ilikf = np.zeros((n, m_breaks + 1))
    pst_ytl[:, 0] = np.eye(m_breaks + 1)[:, 0]
    fyt = _draw_regime_density(float(y[0]), x[0, :], betas, sigma2, m_breaks)
    ilikf[0, :] = fyt
    num = pst_ytl[:, 0] * fyt
    pst_yt[:, 0] = num / np.sum(num)
    for t in range(1, n):
        pst_ytl[:, t] = p.T @ pst_yt[:, t - 1]
        fyt = _draw_regime_density(float(y[t]), x[t, :], betas, sigma2, m_breaks)
        ilikf[t, :] = fyt
        num = pst_ytl[:, t] * fyt
        pst_yt[:, t] = num / np.sum(num)
    likf = np.sum(ilikf * pst_ytl.T, axis=1)
    llikf = float(np.sum(np.log(np.maximum(likf, 1e-12))))
    pst_n[:, -1] = pst_yt[:, -1]
    for t in range(n - 2, 0, -1):
        s_n[t + 1] = _discrete_draw(pst_n[:, t + 1], rng)
        num = pst_yt[:, t] * p[:, s_n[t + 1] - 1]
        pst_n[:, t] = num / np.sum(num)
    s_n[1] = _discrete_draw(pst_n[:, 1], rng)
    pst_n[:, 0] = np.eye(m_breaks + 1)[:, 0]
    s_n[0] = 1
    return pst_n, s_n, llikf


def _draw_transition_matrix(m_breaks: int, s: np.ndarray, a: float, b: float, rng: np.random.Generator) -> np.ndarray:
    p = 0.5 * np.eye(m_breaks + 1)
    for i in range(m_breaks + 1):
        nii = np.sum(s == (i + 1))
        p[i, i] = rng.beta(a + nii, b + 1)
        if i < m_breaks:
            p[i, i + 1] = 1 - p[i, i]
    return p


def run_structural_breaks(target: str = "cpi", horizon: int = 12, nrep: int = 2000, nburn: int = 1000, lags: int = 1, m_init: int = 3, nforerep: int = 2, rng: np.random.Generator | None = None) -> BenchmarkResult:
    """Port of the structural-break benchmark with sequential regimes."""

    rng = rng or np.random.default_rng()
    yraw_full, yraw_lags, _ = _uk_target_series(target, horizon)
    sample = yraw_full.shape[0] - 2
    yraw = yraw_full[: sample + 1]
    yraw_f = yraw_full[sample + 1 : sample + 2]
    x = np.hstack((np.ones((yraw.shape[0] - lags, 1)), mlag2(yraw_lags.reshape(-1, 1), lags)[lags : sample + 1, :]))
    y = yraw[lags:]
    t = y.shape[0]
    k = x.shape[1]
    m_breaks = m_init
    p = 0.5 * np.eye(m_breaks + 1)
    for i in range(m_breaks):
        p[i, i + 1] = 1 - p[i, i]
    betas = 0.3 * np.ones((m_breaks + 1) * k)
    sigma2 = 0.1 * np.ones(m_breaks + 1)
    forecast_draws = []
    for irep in range(nrep + nburn):
        _, s, _ = _draw_states(y, x, m_breaks, betas, sigma2, p, rng)
        for i in range(m_breaks + 1):
            mask = s == (i + 1)
            if np.sum(mask) > k:
                beta_i = np.linalg.lstsq(x[mask, :], y[mask], rcond=None)[0]
                betas[i * k : (i + 1) * k] = beta_i
                resid = y[mask] - x[mask, :] @ beta_i
                sigma2[i] = max(float(np.mean(resid**2)), 1e-4)
            elif i > 0:
                betas[i * k : (i + 1) * k] = betas[(i - 1) * k : i * k]
                sigma2[i] = sigma2[i - 1]
        p = _draw_transition_matrix(m_breaks, s, 1.0, 1.0, rng)
        if irep >= nburn:
            y_fore = np.zeros((nforerep, 1))
            for forep in range(nforerep):
                current_state = s[-1]
                current_beta = betas[(current_state - 1) * k : current_state * k].copy()
                current_sigma = sigma2[current_state - 1]
                p_fore = rng.beta(1.0 + np.sum(s == current_state), 2.0)
                next_state = current_state if p_fore > rng.random() else min(current_state + 1, m_breaks + 1)
                if next_state != current_state:
                    current_beta = current_beta + rng.standard_normal(k) * 0.1
                    current_sigma = float(np.exp(np.log(current_sigma) + 0.1 * rng.standard_normal()))
                x_fore = np.array([1.0, y[-1]])
                y_fore[forep, 0] = x_fore @ current_beta + math.sqrt(current_sigma) * rng.standard_normal()
            forecast_draws.append(y_fore)
    draws = np.vstack(forecast_draws)
    median = np.median(draws, axis=0)
    summary = ForecastSummary(
        msfe=(median - yraw_f[:1]) ** 2,
        mafe=np.abs(median - yraw_f[:1]),
        log_predictive_likelihood=np.array([kernel_predictive_likelihood(float(yraw_f[0]), draws[:, 0])]),
    )
    return BenchmarkResult(forecast_draws=draws, median_forecast=median, actual=yraw_f[:1], summary=summary)
