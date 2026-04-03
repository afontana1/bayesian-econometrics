"""Native TVP model ports and analyst-facing APIs."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..core.regression import weighted_lasso_coordinate_descent
from .stochastic_vol import svrw
from .utils import difference_operator, horseshoe_prior, randn_gibbs, student_t_prior, sur_form


@dataclass(slots=True)
class TVPPosterior:
    """Posterior summary for TVP estimators.

    Attributes
    ----------
    beta_mean:
        Posterior mean or fitted mean coefficient path with shape
        ``(n_obs, n_features)``.
    sigma_mean:
        Posterior mean or fitted volatility path.
    extras:
        Additional saved draws or intermediate arrays.
    """

    beta_mean: np.ndarray
    sigma_mean: np.ndarray
    extras: dict[str, np.ndarray]


@dataclass(slots=True)
class TVPLassoRegression:
    """Penalized time-varying-parameter regression.

    The model estimates TVP state increments under an lasso penalty and then
    reconstructs the full coefficient path.

    Parameters
    ----------
    lambda_grid:
        Optional penalty grid for lasso estimation. If omitted, a default
        log-spaced grid is used.
    """

    lambda_grid: np.ndarray | None = None

    def fit(self, y: np.ndarray, x: np.ndarray) -> TVPPosterior:
        """Fit the TVP lasso approximation.

        Parameters
        ----------
        y:
            Response vector.
        x:
            Predictor matrix with rows aligned to ``y``.

        Returns
        -------
        TVPPosterior
            Fitted coefficient path, variance path, and saved extras.
        """
        y = np.asarray(y, dtype=float).reshape(-1)
        x = np.asarray(x, dtype=float)
        t, p = x.shape
        tp = t * p
        h = difference_operator(t, p)
        h_inv = np.linalg.pinv(h)
        big_g = sur_form(x) @ h_inv

        lambda_grid = np.logspace(-5, -1, 15) if self.lambda_grid is None else self.lambda_grid
        y_centered = y - y.mean()
        mse = []
        coefs = []
        folds = min(5, t)
        fold_ids = np.arange(t) % folds
        for lam in lambda_grid:
            loss = 0.0
            for fold in range(folds):
                train = fold_ids != fold
                test = ~train
                beta = weighted_lasso_coordinate_descent(
                    big_g[train],
                    y_centered[train],
                    penalty_weights=np.ones(tp),
                    lam=float(lam),
                    fit_intercept=False,
                    max_iter=2_000,
                )
                err = y_centered[test] - big_g[test] @ beta
                loss += float(np.mean(err * err))
            beta = weighted_lasso_coordinate_descent(
                big_g,
                y_centered,
                penalty_weights=np.ones(tp),
                lam=float(lam),
                fit_intercept=False,
                max_iter=2_000,
            )
            coefs.append(beta)
            mse.append(loss)
        best = int(np.argmin(np.asarray(mse)))
        beta_diff = coefs[best]
        beta = (h_inv @ beta_diff).reshape(t, p)
        resid = y - np.sum(x * beta, axis=1)
        sigma = np.full(t, float((resid @ resid) / max(t - p, 1)))
        return TVPPosterior(beta_mean=beta, sigma_mean=sigma, extras={"beta_diff": beta_diff})


@dataclass(slots=True)
class KR1TVPRegression:
    """KR1 Gibbs sampler for time-varying-parameter regression.

    This implementation ports the main KR1 workflow: Gaussian draws for the
    stacked state innovations, shrinkage updates for their variances, and a
    stochastic-volatility update for the measurement variance.

    Parameters
    ----------
    ngibbs:
        Number of posterior draws saved after burn-in.
    nburn:
        Number of burn-in iterations.
    prior:
        Shrinkage prior selector. ``1`` maps to the Student-t style update
        used by default in the original workflow.
    seed:
        Random seed for reproducibility.
    """

    ngibbs: int = 1_000
    nburn: int = 200
    prior: int = 1
    seed: int | None = None

    def fit(self, y: np.ndarray, x: np.ndarray) -> TVPPosterior:
        """Fit the KR1 TVP model and return posterior means and draws.

        Parameters
        ----------
        y:
            Response vector.
        x:
            Predictor matrix.

        Returns
        -------
        TVPPosterior
            Posterior mean coefficient path, posterior mean volatility, and
            saved draws in ``extras``.
        """
        y = np.asarray(y, dtype=float).reshape(-1)
        x = np.asarray(x, dtype=float)
        t, p = x.shape
        tp = t * p
        h = difference_operator(t, p)
        h_inv = np.linalg.pinv(h)
        big_g = sur_form(x) @ h_inv

        rng = np.random.default_rng(self.seed)
        q = np.full(tp, 0.01, dtype=float)
        mean = np.zeros(tp, dtype=float)
        b0 = 1e-5 if self.prior == 1 else 0.01
        tau_sq = 1.0
        xi = 1.0
        nu = np.ones(tp, dtype=float)
        isigma_t = np.full(t, 0.1, dtype=float)
        h_state = np.ones(t, dtype=float)
        sig = 0.1

        beta_save = np.zeros((self.ngibbs, t, p), dtype=float)
        sigma_save = np.zeros((self.ngibbs, t), dtype=float)

        for iteration in range(self.ngibbs + self.nburn):
            # Reweight the regression by the current volatility draw before
            # sampling the stacked state innovations.
            xs = isigma_t[:, None] * big_g
            ys = isigma_t * y
            beta_diff = randn_gibbs(ys, xs, mean, q, t, rng)
            beta = (h_inv @ beta_diff).reshape(t, p)

            if self.prior == 1:
                q, _, mean = student_t_prior(beta_diff, b0, rng)
            elif self.prior == 3:
                q, _, mean, _, tau_sq, xi, nu = horseshoe_prior(beta_diff, tp, tau_sq, xi, nu, rng)
            else:
                q, _, mean = student_t_prior(beta_diff, b0, rng)

            y_hat = y - big_g @ beta_diff
            y_star = np.log((y_hat * y_hat) + 1e-6)
            h_state, _ = svrw(y_star, h_state, sig, 4.0, rng)
            isigma_t = np.exp(-0.5 * h_state)
            sigma_t = np.exp(h_state)
            r1 = 1.0 + t - 1.0
            r2 = 0.01 + float(np.sum(np.diff(h_state) ** 2))
            sig = 1.0 / rng.gamma(shape=r1 / 2.0, scale=2.0 / r2)

            if iteration >= self.nburn:
                idx = iteration - self.nburn
                beta_save[idx] = beta
                sigma_save[idx] = sigma_t

        return TVPPosterior(
            beta_mean=beta_save.mean(axis=0),
            sigma_mean=sigma_save.mean(axis=0),
            extras={"beta_draws": beta_save, "sigma_draws": sigma_save},
        )
