"""Dedicated Skinny Gibbs demonstration workflow."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .math_utils import normal_pdf, student_t_pdf
from .samplers import bernoulli_mv_sample, randn_gibbs


@dataclass(slots=True)
class SkinnyGibbsConfig:
    """Configuration for the standalone Skinny Gibbs demo."""

    sample_size: int = 200
    predictors: int = 2000
    nsave: int = 2000
    nburn: int = 2000
    progress_every: int = 100
    pi0: float = 0.01
    b0: float = 1.0
    sigma_sim: float = 0.5

    @property
    def total_draws(self) -> int:
        return self.nsave + self.nburn


def generate_skinny_gibbs_demo_data(
    config: SkinnyGibbsConfig,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate the synthetic high-dimensional dataset used by the demo."""
    rng = rng or np.random.default_rng()
    x = rng.normal(size=(config.sample_size, config.predictors))
    beta_true = np.zeros(config.predictors)
    beta_true[[0, 1, 3, 6, 99]] = np.array([0.9, 1.1, 0.7, 0.8, -4.2])
    y = x @ beta_true + config.sigma_sim * rng.normal(size=config.sample_size)
    return y, x, beta_true


def run_skinny_gibbs(
    y: np.ndarray,
    x: np.ndarray,
    config: SkinnyGibbsConfig,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run the specialized Skinny Gibbs sampler and return stored draws."""
    rng = rng or np.random.default_rng()
    t, p = x.shape

    beta_draws = np.zeros((config.nsave, p))
    gamma_draws = np.zeros((config.nsave, p))
    sigma2_draws = np.zeros(config.nsave)

    tau0 = config.b0 / t
    fvalue = student_t_pdf(np.sqrt(2.1 * np.log(p + 1)), 5.0)
    tau1 = np.full(p, max(100.0 * tau0, config.pi0 * tau0 / ((1.0 - config.pi0) * fvalue)))

    stau0 = np.sqrt(tau0)
    stau1 = np.sqrt(tau1)
    v_i_sqrt = np.sqrt(1.0 / (t + 1.0 / tau0))
    xx = np.diag(x.T @ x)

    beta = np.zeros(p)
    gamma = np.zeros(p, dtype=int)
    sigma2 = 0.1

    print("Now you are running Skinny Gibbs")
    for iteration in range(1, config.total_draws + 1):
        if iteration % config.progress_every == 0:
            print(iteration)

        index_a = np.flatnonzero(gamma == 1)
        index_i = np.flatnonzero(gamma == 0)

        beta_a = randn_gibbs(y=y, x=x[:, index_a], lambda_diag=tau1[index_a], sigma2=sigma2, rng=rng)
        beta_i = rng.normal(loc=0.0, scale=v_i_sqrt, size=index_i.shape[0])

        beta[index_a] = beta_a
        beta[index_i] = beta_i

        l0 = (1.0 - config.pi0) * normal_pdf(beta, 0.0, stau0)
        l1 = config.pi0 * normal_pdf(beta, 0.0, stau1)
        xg = x * (beta * gamma)
        sxg = np.sum(xg, axis=1)
        sse = y[:, None] - sxg[:, None] + xg
        correction = np.sum(((x * beta) / sigma2) * sse, axis=0) + 0.5 * (xx * (1.0 - 1.0 / sigma2)) * (beta**2)
        # Work on the log scale to avoid overflow before applying the original 1e10 cap.
        log_temp = np.log(l1 / np.maximum(l0, 1e-12)) + correction
        temp = np.exp(np.clip(log_temp, a_min=-745.0, a_max=np.log(1e10)))
        gamma = bernoulli_mv_sample(rng, temp / (1.0 + temp))

        active = np.flatnonzero(gamma == 1)
        beta_active = beta[active]
        x_active = x[:, active]
        c1 = active.shape[0] + t
        psi = np.sum((y - x_active @ beta_active) ** 2)
        if active.size:
            c2 = beta_active.T @ np.diag(1.0 / tau1[active]) @ beta_active + psi
        else:
            c2 = psi
        sigma2 = 1.0 / rng.gamma(shape=c1 / 2.0, scale=2.0 / max(c2, 1e-12))

        if iteration > config.nburn:
            idx = iteration - config.nburn - 1
            beta_draws[idx, :] = beta
            gamma_draws[idx, :] = gamma
            sigma2_draws[idx] = sigma2

    return beta_draws, gamma_draws, sigma2_draws
