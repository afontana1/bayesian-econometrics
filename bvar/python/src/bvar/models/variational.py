"""Variational dynamic variable-selection models."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import gammaln, psi


def _log_normal_pdf(x: np.ndarray, mu: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    """Elementwise log density of a Gaussian variable."""

    safe_sigma = np.where(sigma <= 0.0, np.nan, sigma)
    return np.log(1.0 / (np.sqrt(2.0 * np.pi) * safe_sigma)) - 0.5 * ((x - mu) / safe_sigma) ** 2


def _kl_gamma(pa: np.ndarray, pb: np.ndarray, qa: float, qb: float) -> np.ndarray:
    """KL divergence between Gamma distributions, vectorized by row."""

    qa_arr = np.full_like(pa, qa, dtype=float)
    qb_arr = np.full_like(pb, qb, dtype=float)
    return np.sum(
        pa * np.log(pb)
        - gammaln(pa)
        - qa_arr * np.log(qb_arr)
        + gammaln(qa_arr)
        + (pa - qa_arr) * (psi(pa) - np.log(pb))
        - (pb - qb_arr) * pa / pb,
        axis=1,
    )


@dataclass(frozen=True)
class VBDVSResult:
    """Posterior state estimates for dynamic variable selection."""

    beta: np.ndarray
    variance: np.ndarray
    sigma_t: np.ndarray
    selection_probabilities: np.ndarray
    elbo: float


class VBDVSModel:
    """Offline variational Bayes dynamic variable selection regression."""

    def __init__(
        self,
        name: str = "VBDVS",
        protected_predictors: int = 0,
        max_iter: int = 200,
        prior_mode: int = 2,
        delta: float = 0.8,
        c0: float = 100.0,
        h0: float = 12.0,
    ):
        self.name = name
        self.protected_predictors = protected_predictors
        self.max_iter = max_iter
        self.prior_mode = prior_mode
        self.delta = delta
        self.c0 = c0
        self.h0 = h0

    def fit_regression(self, y: np.ndarray, x: np.ndarray) -> VBDVSResult:
        """Fit the original VBDVS state-space regression model."""

        y = np.asarray(y, dtype=float).reshape(-1)
        x = np.asarray(x, dtype=float)
        t_obs, n_predictors = x.shape

        m0 = np.zeros(n_predictors, dtype=float)
        s0 = 4.0 * np.eye(n_predictors, dtype=float)
        ct = np.ones((t_obs, n_predictors), dtype=float)
        dt = np.ones((t_obs, n_predictors), dtype=float)
        at = np.ones(t_obs, dtype=float)
        bt = np.ones(t_obs, dtype=float)

        if self.prior_mode == 2:
            gt = np.ones((t_obs, n_predictors), dtype=float)
            ht = np.ones((t_obs, n_predictors), dtype=float)
            tau_1 = gt / ht
            tau_0 = (0.01**2) * tau_1
            pi0 = np.full(t_obs, 0.1, dtype=float)
            tv_probs = np.ones((t_obs, n_predictors), dtype=float)
        else:
            gt = np.ones((t_obs, n_predictors), dtype=float)
            ht = np.ones((t_obs, n_predictors), dtype=float)
            tau_1 = gt / ht
            tau_0 = np.zeros_like(tau_1)
            pi0 = np.zeros(t_obs, dtype=float)
            tv_probs = np.zeros((t_obs, n_predictors), dtype=float)

        sigma_t = np.full(t_obs, 1e-5, dtype=float)
        s_tinv = np.ones(t_obs, dtype=float)
        mtt = np.zeros((n_predictors, t_obs), dtype=float)
        mt1t = np.zeros((n_predictors, t_obs), dtype=float)
        mtt1 = np.zeros((n_predictors, t_obs), dtype=float)
        stt = np.zeros((n_predictors, n_predictors, t_obs), dtype=float)
        stt1 = np.zeros((n_predictors, n_predictors, t_obs), dtype=float)
        lambda_t = np.zeros((t_obs, n_predictors), dtype=float)
        q_t = np.ones((t_obs, n_predictors), dtype=float)
        q_tilde = np.zeros((n_predictors, n_predictors, t_obs), dtype=float)
        f_tilde = np.zeros((n_predictors, n_predictors, t_obs), dtype=float)

        threshold = 1.0e-4
        f_new = 0.0
        f_old = 1.0
        iteration = 1

        while iteration < self.max_iter and abs(f_new - f_old) > threshold:
            for t in range(t_obs):
                q_tilde[:, :, t] = np.diag(1.0 / (q_t[t, :] + lambda_t[t, :]))
                f_tilde[:, :, t] = q_tilde[:, :, t] @ np.diag(q_t[t, :])
                if t == 0:
                    mtt1[:, t] = f_tilde[:, :, t] @ m0
                    stt1[:, :, t] = f_tilde[:, :, t] @ s0 @ f_tilde[:, :, t].T
                else:
                    mtt1[:, t] = f_tilde[:, :, t] @ mtt[:, t - 1]
                    stt1[:, :, t] = f_tilde[:, :, t] @ stt[:, :, t - 1] @ f_tilde[:, :, t].T + q_tilde[:, :, t]

                sx = stt1[:, :, t] @ x[t, :]
                kt = sx / (x[t, :] @ sx + sigma_t[t])
                mtt[:, t] = mtt1[:, t] + kt * (y[t] - x[t, :] @ mtt1[:, t])
                stt[:, :, t] = (np.eye(n_predictors) - np.outer(kt, x[t, :])) @ stt1[:, :, t]

            mt1t[:, -1] = mtt[:, -1]
            st1t = np.zeros_like(stt)
            st1t[:, :, -1] = stt[:, :, -1]
            for t in range(t_obs - 2, -1, -1):
                c_mat = (stt[:, :, t] @ f_tilde[:, :, t + 1]) @ np.linalg.inv(stt1[:, :, t + 1])
                mt1t[:, t] = mtt[:, t] + c_mat @ (mt1t[:, t + 1] - mtt1[:, t + 1])
                st1t[:, :, t] = stt[:, :, t] + c_mat @ (st1t[:, :, t + 1] - stt1[:, :, t + 1]) @ c_mat.T

            for t in range(t_obs):
                eyef = (np.eye(n_predictors) - 2.0 * f_tilde[:, :, t]).T
                if t == 0:
                    d_mat = st1t[:, :, t] + np.outer(mt1t[:, t], mt1t[:, t]) + (s0 + np.outer(m0, m0)) @ eyef
                else:
                    d_mat = (
                        st1t[:, :, t]
                        + np.outer(mt1t[:, t], mt1t[:, t])
                        + (st1t[:, :, t - 1] + np.outer(mt1t[:, t - 1], mt1t[:, t - 1])) @ eyef
                    )

                if self.prior_mode == 2:
                    gt[t, :] = 1.0 + 0.5
                    ht[t, :] = self.h0 + (mt1t[:, t] ** 2 + np.abs(np.diag(st1t[:, :, t]))) / 2.0
                    tau_1[t, :] = ht[t, :] / gt[t, :]
                    tau_0[t, :] = (0.01**2) * tau_1[t, :]
                    l0 = _log_normal_pdf(mt1t[:, t], np.zeros(n_predictors), np.sqrt(tau_0[t, :])) + 1e-20
                    l1 = _log_normal_pdf(mt1t[:, t], np.zeros(n_predictors), np.sqrt(tau_1[t, :])) + 1e-20
                    gamma = 1.0 / (1.0 + ((1.0 - pi0[t]) / pi0[t]) * np.exp(l0 - l1))
                    pi0[t] = (1.0 + np.sum(gamma == 1.0)) / (2.0 + n_predictors)
                    tv_probs[t, :] = gamma
                    lambda_t[t, :] = 1.0 / (((1.0 - gamma) ** 2) * tau_0[t, :] + (gamma**2) * tau_1[t, :])
                    lambda_t[t, : self.protected_predictors] = 0.0

                ct[t, :] = self.c0 + 0.5
                dt[t, :] = 1.0 + np.maximum(1e-10, np.diag(d_mat) / 2.0)
                q_t[t, :] = ct[t, :] / dt[t, :]

            ystar = y
            xstar = (x - x.mean(axis=0)) / np.where(x.std(axis=0, ddof=0) == 0.0, 1.0, x.std(axis=0, ddof=0))
            for t in range(t_obs):
                temp = (ystar[t] - xstar[t, :] @ mt1t[:, t]) ** 2
                if t == 0:
                    at[t] = self.delta * 1e-2 + 1.0
                    bt[t] = self.delta * 1e-2 + temp
                else:
                    at[t] = self.delta * at[t - 1] + 1.0
                    bt[t] = self.delta * bt[t - 1] + temp
                s_tinv[t] = at[t] / bt[t]
            phi = np.zeros(t_obs, dtype=float)
            phi[-1] = at[-1] / bt[-1]
            for t in range(t_obs - 2, -1, -1):
                phi[t] = (1.0 - self.delta) * s_tinv[t] + self.delta * phi[t + 1]
            sigma_t = 1.0 / phi

            f_old = f_new
            f_new = float(
                np.linalg.norm(_log_normal_pdf(y, np.sum(x * mt1t.T, axis=1), sigma_t))
                - np.sum(_kl_gamma(gt, ht, 1.0, self.h0))
                - np.sum(_kl_gamma(ct, dt, self.c0, 1.0))
            )
            iteration += 1

        return VBDVSResult(
            beta=mt1t.T,
            variance=st1t,
            sigma_t=sigma_t,
            selection_probabilities=tv_probs,
            elbo=f_new,
        )


@dataclass(frozen=True)
class VBVSResult:
    """Posterior state estimates for static variational variable selection."""

    beta: np.ndarray
    sigma_t: np.ndarray
    selection_probabilities: np.ndarray
    elbo: float


class VBVSModel:
    """Static variational Bayesian variable selection regression."""

    def __init__(
        self,
        name: str = "VBVS",
        protected_predictors: int = 0,
        max_iter: int = 200,
        delta: float = 0.8,
        h0: float = 12.0,
        g0: float = 1.0,
    ):
        self.name = name
        self.protected_predictors = protected_predictors
        self.max_iter = max_iter
        self.delta = delta
        self.h0 = h0
        self.g0 = g0

    def fit_regression(self, y: np.ndarray, x: np.ndarray) -> VBVSResult:
        """Fit the static VBVS regression from the MATLAB code."""

        y = np.asarray(y, dtype=float).reshape(-1)
        x = np.asarray(x, dtype=float)
        t_obs, n_predictors = x.shape
        tp = t_obs * n_predictors

        h = np.eye(tp)
        for row in range(n_predictors, tp):
            h[row, row - n_predictors] = -1.0
        h_inv = np.linalg.inv(h)

        x_sur = np.zeros((t_obs, tp), dtype=float)
        for t in range(t_obs):
            x_sur[t, t * n_predictors : (t + 1) * n_predictors] = x[t, :]
        x_big = x_sur @ h_inv

        gt = np.ones((t_obs, n_predictors), dtype=float)
        ht = np.ones((t_obs, n_predictors), dtype=float)
        tau_1 = gt / ht
        tau_0 = (0.01**2) * tau_1
        pi0 = np.full(t_obs, 0.1, dtype=float)
        tv_probs = np.ones((t_obs, n_predictors), dtype=float)
        at = np.ones(t_obs, dtype=float)
        bt = np.ones(t_obs, dtype=float)
        sigma_t = np.full(t_obs, 1e-5, dtype=float)
        lambda_t = np.full(tp, 0.1, dtype=float)

        threshold = 1.0e-4
        f_new = 0.0
        f_old = 1.0
        iteration = 1
        offset = 0.0015
        c = 1.0

        while iteration < self.max_iter and abs(f_new - f_old) > threshold:
            s = np.diag(1.0 / np.sqrt(sigma_t))
            xs = s @ x_big
            ys = s @ y
            u = lambda_t[:, None] * xs.T
            v_star = np.linalg.solve((xs @ u) + np.eye(t_obs), ys)
            mb = (u @ v_star).reshape(-1)
            mbmat = np.cumsum(mb.reshape(n_predictors, t_obs).T, axis=0)

            for t in range(t_obs):
                block = mb[t * n_predictors : (t + 1) * n_predictors]
                gt[t, :] = self.g0 + 0.5
                ht[t, :] = self.h0 + (block**2) / 2.0
                tau_1[t, :] = ht[t, :] / gt[t, :]
                tau_0[t, :] = (0.01**2) * tau_1[t, :]
                l0 = _log_normal_pdf(block, np.zeros(n_predictors), np.sqrt(tau_0[t, :])) + 1e-20
                l1 = _log_normal_pdf(block, np.zeros(n_predictors), np.sqrt(tau_1[t, :])) + 1e-20
                gamma = 1.0 / (1.0 + ((1.0 - pi0[t]) / pi0[t]) * np.exp(l0 - l1))
                pi0[t] = (1.0 + np.sum(gamma == 1.0)) / (2.0 + n_predictors)
                tv_probs[t, :] = gamma
                lambda_t[t * n_predictors : (t + 1) * n_predictors] = ((1.0 - gamma) ** 2) * tau_0[t, :] + (gamma**2) * tau_1[t, :]
                lambda_t[t * n_predictors : t * n_predictors + self.protected_predictors] = 0.0

            s_tinv = np.zeros(t_obs, dtype=float)
            for t in range(t_obs):
                temp = x[t, :] @ np.outer(mbmat[t, :], mbmat[t, :]) @ x[t, :].T - 2.0 * x[t, :] @ mbmat[t, :] * y[t] + (1.0 + offset) * y[t] * y[t]
                if t == 0:
                    at[t] = 1e-2 + 0.5
                    bt[t] = 1e-2 + temp / 2.0
                else:
                    at[t] = self.delta * at[t - 1] + 0.5
                    bt[t] = self.delta * bt[t - 1] + temp / 2.0
                s_tinv[t] = at[t] / bt[t]
            phi = np.zeros(t_obs, dtype=float)
            phi[-1] = at[-1] / bt[-1]
            for t in range(t_obs - 2, -1, -1):
                phi[t] = (1.0 - self.delta) * s_tinv[t] + self.delta * phi[t + 1]
            sigma_t = 1.0 / phi

            f_old = f_new
            f_new = float(np.linalg.norm(_log_normal_pdf(y, np.sum(x * mbmat, axis=1), sigma_t)) - np.sum(_kl_gamma(gt, ht, self.g0, self.h0)))
            iteration += 1

        return VBVSResult(beta=mbmat, sigma_t=sigma_t, selection_probabilities=tv_probs, elbo=f_new)
