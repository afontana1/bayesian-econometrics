"""Small statistical helpers ported from the MATLAB utilities."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.stats import chi2, gaussian_kde


def reverse_rows(x: np.ndarray) -> np.ndarray:
    """Reverse row order."""

    return np.flipud(np.asarray(x))


def combntns(choicevec: np.ndarray | list[int], choose: int) -> np.ndarray:
    """Recursive combination generator matching ``combntns.m``."""

    choicevec = np.asarray(choicevec).reshape(-1)
    if choicevec.ndim != 1:
        raise ValueError("Input choices must be a vector")
    choices = choicevec.shape[0]
    if choices < choose:
        raise ValueError("Not enough choices to choose that many")
    if choices == choose:
        return choicevec.reshape(1, -1)
    if choose == 1:
        return choicevec.reshape(-1, 1)
    rows = []
    for i in range(choices - choose + 1):
        tempout = combntns(choicevec[i + 1 :], choose - 1)
        left = np.full((tempout.shape[0], 1), choicevec[i])
        rows.append(np.hstack((left, tempout)))
    return np.vstack(rows)


def seasonality_test(yy: np.ndarray, tsize: float) -> int:
    """Monthly seasonality test ported from ``sadet.m``."""

    yy = np.asarray(yy, dtype=float).reshape(-1, 1)
    cvarsa = np.ones((yy.shape[0], 1))
    idm = math.floor(yy.shape[0] / 12) + 1
    sdm = np.tile(np.eye(12), (idm, 1))
    sdm = np.hstack((cvarsa, sdm[: yy.shape[0], 1:12]))
    temp = np.hstack((yy, sdm))
    temp = temp[~np.isnan(temp).any(axis=1)]
    if temp.shape[0] < 48:
        return 2
    yas = temp[:, 0:1]
    sdm = temp[:, 1:]
    bsa = np.linalg.solve(sdm.T @ sdm, sdm.T @ yas)
    err = yas - sdm @ bsa
    s2hat = np.sum(err**2) / (yas.shape[0] - sdm.shape[1])
    vb = s2hat * np.linalg.inv(sdm.T @ sdm)
    wstat = float(bsa[1:].T @ np.linalg.inv(vb[1:, 1:]) @ bsa[1:])
    pv = 1 - chi2.cdf(wstat, 11)
    return int(pv <= tsize)


def normal_pdf(y: float, mean: float, variance: float) -> float:
    """Scalar normal density with variance parameterization."""

    variance = max(float(variance), 1e-12)
    return (1.0 / math.sqrt(2.0 * math.pi * variance)) * math.exp(-0.5 * ((y - mean) ** 2) / variance)


def kernel_predictive_likelihood(observation: float, draws: np.ndarray) -> float:
    """Estimate predictive likelihood using a Gaussian KDE over simulation draws."""

    draws = np.asarray(draws, dtype=float).reshape(-1)
    if draws.size < 2 or np.allclose(draws, draws[0]):
        return normal_pdf(observation, float(draws[0]), 1e-6)
    kde = gaussian_kde(draws)
    return float(kde.evaluate([observation])[0])


@dataclass(slots=True)
class ForecastSummary:
    """Common forecast evaluation outputs."""

    msfe: np.ndarray
    mafe: np.ndarray
    log_predictive_likelihood: np.ndarray
