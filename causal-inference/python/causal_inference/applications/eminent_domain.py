from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..core.cv import one_standard_error_rule
from ..core.datasets import load_eminent_domain_dataset, write_matrix_csv
from ..core.design import dummy_matrix, project_out, recode
from ..core.inference import heteroskedastic_se
from ..core.lasso import feasible_post_lasso, rule_of_thumb_lambda
from ..paths import REPO_ROOT


@dataclass(frozen=True)
class EminentDomainEstimate:
    beta: float
    standard_error: float


@dataclass(frozen=True)
class EminentDomainResults:
    ols: EminentDomainEstimate
    lasso_rule_of_thumb: EminentDomainEstimate | None
    lasso_cross_validated: EminentDomainEstimate | None
    democrat_baseline: EminentDomainEstimate
    selected_instruments_rule_of_thumb: int
    selected_instruments_cv: int


def _merge_probability_controls(panel: np.ndarray, probabilities: np.ndarray) -> dict[str, np.ndarray]:
    index = {
        (int(row["Scircuit"]), int(row["Syear"])): row
        for row in probabilities
    }
    merged: dict[str, np.ndarray] = {}
    for name in probabilities.dtype.names[2:]:
        values = np.zeros(panel.shape[0], dtype=float)
        for row_index, row in enumerate(panel):
            matched = index[(int(row["circuit"]), int(row["year"]))]
            values[row_index] = matched[name]
        merged[f"F_{name}"] = values
    return merged


def _collapse_to_circuit_year(values: np.ndarray, circuit_year_dummies: np.ndarray) -> np.ndarray:
    return np.linalg.inv(circuit_year_dummies.T @ circuit_year_dummies) @ (circuit_year_dummies.T @ values)


def _prepare_design() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    dataset = load_eminent_domain_dataset()
    panel = dataset.panel
    merged = _merge_probability_controls(panel, dataset.probabilities)

    year = panel["year"].astype(int)
    circuit = panel["circuit"].astype(int)
    iyear = dummy_matrix(year, drop_first=True)
    icircuit = dummy_matrix(circuit, drop_first=True)
    circuit_trends = icircuit * year[:, None]
    constant = np.ones((panel.shape[0], 1))

    circuit_year = recode((recode(circuit) - 1) * recode(year).max() + recode(year))
    dt = dummy_matrix(circuit_year, drop_first=False)

    y = panel["logpriceindex"].reshape(-1, 1)
    d = panel["numpro_casecat_12"].reshape(-1, 1)
    x = np.column_stack([panel["missing_cy_12"], panel["numcasecat_12"], icircuit, iyear, circuit_trends, constant])

    z_columns = [
        "numpanels1x_noreligion", "numpanels1x_jd_public", "numpanels1x_dem", "numpanels2x_dem",
        "numpanels3x_dem", "numpanels1x_dem", "numpanels1x_dem", "numpanels1x_female",
        "numpanels2x_female", "numpanels3x_female", "numpanels1x_nonwhite", "numpanels2x_nonwhite",
        "numpanels3x_nonwhite", "numpanels1x_black", "numpanels2x_black", "numpanels3x_black",
        "numpanels1x_jewish", "numpanels2x_jewish", "numpanels3x_jewish", "numpanels1x_catholic",
        "numpanels2x_catholic", "numpanels3x_catholic", "numpanels2x_noreligion", "numpanels3x_noreligion",
        "numpanels1x_instate_ba", "numpanels2x_instate_ba", "numpanels3x_instate_ba", "numpanels1x_ba_public",
        "numpanels2x_ba_public", "numpanels3x_ba_public", "numpanels2x_jd_public", "numpanels3x_jd_public",
        "numpanels1x_jd_public", "numpanels1x_jd_public", "numpanels1x_elev", "numpanels2x_elev",
        "numpanels3x_elev", "numpanels1x_elev", "numpanels1x_elev", "numpanels1x_female_black",
        "numpanels2x_female_black", "numpanels3x_female_black", "numpanels1x_female_noreligion",
        "numpanels2x_female_noreligion", "numpanels3x_female_noreligion", "numpanels1x_black_noreligion",
        "numpanels2x_black_noreligion", "numpanels3x_black_noreligion", "numpanels1x_female_jd_public",
        "numpanels2x_female_jd_public", "numpanels3x_female_jd_public", "numpanels1x_black_jd_public",
        "numpanels2x_black_jd_public", "numpanels3x_black_jd_public", "numpanels1x_noreligion_jd_pub",
        "numpanels2x_noreligion_jd_pub", "numpanels3x_noreligion_jd_pub", "numpanels1x_mainline",
        "numpanels2x_mainline", "numpanels3x_mainline", "numpanels1x_evangelical", "numpanels2x_evangelical",
        "numpanels3x_evangelical", "numpanels1x_protestant", "numpanels2x_protestant", "numpanels3x_protestant",
    ]
    z = np.column_stack([panel[name] for name in z_columns])
    z[:, 5] = panel["numpanels1x_dem"] ** 2
    z[:, 6] = panel["numpanels1x_dem"] ** 3
    z[:, 32] = (panel["numpanels1x_jd_public"] ** 2) / 5.0
    z[:, 33] = (panel["numpanels1x_jd_public"] ** 3) / 25.0
    z[:, 37] = panel["numpanels1x_elev"] ** 2
    z[:, 38] = panel["numpanels1x_elev"] ** 3

    x_probability_columns = [
        "F_prob_1x_dem", "F_prob_2x_dem", "F_prob_3x_dem", "F_prob_1x_female", "F_prob_2x_female",
        "F_prob_3x_female", "F_prob_1x_nonwhite", "F_prob_2x_nonwhite", "F_prob_3x_nonwhite",
        "F_prob_1x_black", "F_prob_2x_black", "F_prob_3x_black", "F_prob_1x_jewish", "F_prob_2x_jewish",
        "F_prob_3x_jewish", "F_prob_1x_catholic", "F_prob_2x_catholic", "F_prob_3x_catholic",
        "F_prob_1x_noreligion", "F_prob_2x_noreligion", "F_prob_3x_noreligion", "F_prob_1x_instate_ba",
        "F_prob_2x_instate_ba", "F_prob_3x_instate_ba", "F_prob_1x_ba_public", "F_prob_2x_ba_public",
        "F_prob_3x_ba_public", "F_prob_1x_jd_public", "F_prob_2x_jd_public", "F_prob_3x_jd_public",
        "F_prob_1x_elev", "F_prob_2x_elev", "F_prob_3x_elev", "F_prob_1x_female_black",
        "F_prob_2x_female_black", "F_prob_3x_female_black", "F_prob_1x_female_noreligion",
        "F_prob_2x_female_noreligion", "F_prob_3x_female_noreligion", "F_prob_1x_black_noreligion",
        "F_prob_2x_black_noreligion", "F_prob_3x_black_noreligion", "F_prob_1x_female_jd_public",
        "F_prob_2x_female_jd_public", "F_prob_3x_female_jd_public", "F_prob_1x_black_jd_public",
        "F_prob_2x_black_jd_public", "F_prob_3x_black_jd_public", "F_prob_1x_noreligion_jd_public",
        "F_prob_2x_noreligion_jd_public", "F_prob_3x_noreligion_jd_public", "F_prob_1x_mainline",
        "F_prob_2x_mainline", "F_prob_3x_mainline", "F_prob_1x_evangelical", "F_prob_2x_evangelical",
        "F_prob_3x_evangelical", "F_prob_1x_protestant", "F_prob_2x_protestant", "F_prob_3x_protestant",
    ]
    xp = np.column_stack([merged[name] for name in x_probability_columns])

    keep_z = z.mean(axis=0) >= 0.05
    z = z[:, keep_z]
    democrat_mask = np.zeros(keep_z.sum(), dtype=bool)
    democrat_mask[np.where(keep_z)[0].tolist().index(2)] = True
    keep_xp = xp.mean(axis=0) >= 0.05
    x = np.column_stack([x, xp[:, keep_xp]])

    collapsed_x = _collapse_to_circuit_year(x, dt)
    collapsed_y = _collapse_to_circuit_year(y, dt)
    collapsed_d = _collapse_to_circuit_year(d, dt)
    collapsed_z = _collapse_to_circuit_year(z, dt)
    return collapsed_y, collapsed_d, collapsed_z, collapsed_x, democrat_mask


def _partial_out(y: np.ndarray, d: np.ndarray, z: np.ndarray, x: np.ndarray, democrat_mask: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    xx_inverse = np.linalg.inv(x.T @ x)
    my = y - x @ (xx_inverse @ (x.T @ y))
    md = d - x @ (xx_inverse @ (x.T @ d))
    mz = z - x @ (xx_inverse @ (x.T @ z))

    keep = mz.std(axis=0) > 1e-6
    mz = mz[:, keep]
    democrat_mask = democrat_mask[keep]
    correlations = np.corrcoef(mz, rowvar=False)
    drop = np.unique(np.argwhere(np.abs(np.tril(correlations - np.eye(correlations.shape[0]))) > 0.99)[:, 0]) if mz.shape[1] else np.array([], dtype=int)
    keep_indices = np.array([index for index in range(mz.shape[1]) if index not in drop], dtype=int)
    return my, md, mz[:, keep_indices], x, democrat_mask[keep_indices]


def _estimate_ols(y: np.ndarray, d: np.ndarray, control_count: int) -> EminentDomainEstimate:
    beta = np.linalg.lstsq(d, y, rcond=None)[0]
    residuals = y - d @ beta
    se = np.sqrt((y.shape[0] - 1) / (y.shape[0] - control_count - 1)) * heteroskedastic_se(d, residuals, np.linalg.inv(d.T @ d))[0][0]
    return EminentDomainEstimate(float(beta[0, 0]), float(se))


def _estimate_iv(y: np.ndarray, d: np.ndarray, z: np.ndarray, control_count: int) -> EminentDomainEstimate:
    first_stage = np.linalg.inv(z.T @ z) @ (z.T @ d)
    tsls = np.linalg.inv((d.T @ z) @ np.linalg.inv(z.T @ z) @ (z.T @ d)) @ ((d.T @ z) @ np.linalg.inv(z.T @ z) @ (z.T @ y))
    residuals = y - d @ tsls
    se = np.sqrt((y.shape[0] - 1) / (y.shape[0] - control_count - 1)) * heteroskedastic_se(
        z,
        residuals,
        np.linalg.inv((d.T @ z) @ np.linalg.inv(z.T @ z) @ (z.T @ d)) @ ((d.T @ z) @ np.linalg.inv(z.T @ z)),
    )[0][0]
    _ = first_stage
    return EminentDomainEstimate(float(tsls[0, 0]), float(se))


def run() -> EminentDomainResults:
    y, d, z, x, democrat_mask = _prepare_design()
    y, d, z, x, democrat_mask = _partial_out(y, d, z, x, democrat_mask)
    n = z.shape[0]
    p = z.shape[1]
    control_count = x.shape[1]

    ols = _estimate_ols(y, d, control_count)

    gamma = 0.1 / np.log(max(p, n))
    lambda_rule = rule_of_thumb_lambda(n, p, gamma)
    rule = feasible_post_lasso(d, z, lambda_value=lambda_rule)
    rule_estimate = _estimate_iv(y, d, z[:, rule.selected_mask], control_count) if rule.selected_mask.any() else None

    rng = np.random.default_rng(13100705)
    groups = rng.random(n)
    boundaries = np.concatenate(([0.0], np.quantile(groups, np.arange(0.1, 1.0, 0.1)), [1.0]))
    fold_count = 10
    lambda_grid = np.arange(70, 131, 2, dtype=float)
    losses = np.zeros((lambda_grid.size, fold_count))
    for lambda_index, candidate_lambda in enumerate(lambda_grid):
        for fold in range(fold_count):
            pred = (groups > boundaries[fold]) & (groups <= boundaries[fold + 1])
            est = ~pred
            x_est = x[est, :]
            md_est = d[est, :] - x_est @ np.linalg.lstsq(x_est, d[est, :], rcond=None)[0]
            mz_est = z[est, :] - x_est @ np.linalg.lstsq(x_est, z[est, :], rcond=None)[0]
            keep = mz_est.std(axis=0) > 1e-6
            mz_est = mz_est[:, keep]
            z_fit = z[:, keep]
            if mz_est.shape[1] == 0:
                continue
            correlations = np.corrcoef(mz_est, rowvar=False)
            drop = np.unique(np.argwhere(np.abs(np.tril(correlations - np.eye(correlations.shape[0]))) > 0.99)[:, 0]) if mz_est.shape[1] else np.array([], dtype=int)
            keep_indices = np.array([index for index in range(mz_est.shape[1]) if index not in drop], dtype=int)
            mz_est = mz_est[:, keep_indices]
            z_fit = z_fit[:, keep_indices]
            model = feasible_post_lasso(md_est, mz_est, lambda_value=candidate_lambda)
            selected = model.selected_mask
            design_est = np.column_stack([x[est, :], z_fit[est, :][:, selected]])
            design_pred = np.column_stack([x[pred, :], z_fit[pred, :][:, selected]])
            prediction = design_pred @ np.linalg.lstsq(design_est, d[est, :], rcond=None)[0]
            losses[lambda_index, fold] = float(np.square(d[pred, :] - prediction).sum())

    lambda_cv = one_standard_error_rule(losses, lambda_grid, fold_count=fold_count).lambda_value
    cv = feasible_post_lasso(d, z, lambda_value=lambda_cv)
    cv_estimate = _estimate_iv(y, d, z[:, cv.selected_mask], control_count) if cv.selected_mask.any() else None
    democrat_estimate = _estimate_iv(y, d, z[:, democrat_mask], control_count)

    return EminentDomainResults(
        ols=ols,
        lasso_rule_of_thumb=rule_estimate,
        lasso_cross_validated=cv_estimate,
        democrat_baseline=democrat_estimate,
        selected_instruments_rule_of_thumb=int(rule.selected_mask.sum()),
        selected_instruments_cv=int(cv.selected_mask.sum()),
    )


def export_stata_style_data(output_path: Path | None = None) -> Path:
    y, d, z, x, _ = _prepare_design()
    y, d, z, x, _ = _partial_out(y, d, z, x, np.zeros(z.shape[1], dtype=bool))
    output = output_path or (REPO_ROOT / "python" / "outputs" / "CSExampleData.csv")
    headers = ["CSIndex", "NumProCase"] + [f"Z{index + 1}" for index in range(z.shape[1])]
    write_matrix_csv(output, headers, np.column_stack([y, d, z]))
    return output
