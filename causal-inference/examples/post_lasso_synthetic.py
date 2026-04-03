from __future__ import annotations

import numpy as np

from _bootstrap import add_python_root_to_path

add_python_root_to_path()

from causal_inference.core.cv import one_standard_error_rule
from causal_inference.core.lasso import feasible_post_lasso


def main() -> None:
    rng = np.random.default_rng(1234)
    n = 250
    p = 12

    x = rng.normal(size=(n, p))
    true_beta = np.array([2.0, -1.5, 0.75] + [0.0] * (p - 3))
    y = x @ true_beta + rng.normal(scale=0.5, size=n)

    centered_x = x - x.mean(axis=0)
    centered_y = y - y.mean()

    lambda_grid = np.arange(10.0, 70.0, 5.0)
    fold_count = 5
    groups = rng.integers(0, fold_count, size=n)
    losses = np.zeros((lambda_grid.size, fold_count))

    for lambda_index, candidate_lambda in enumerate(lambda_grid):
        for fold in range(fold_count):
            pred = groups == fold
            est = ~pred
            model = feasible_post_lasso(
                centered_y[est],
                centered_x[est, :],
                lambda_value=float(candidate_lambda),
            )
            selected = model.selected_mask
            if selected.any():
                beta = np.linalg.lstsq(centered_x[est, :][:, selected], centered_y[est], rcond=None)[0]
                prediction = centered_x[pred, :][:, selected] @ beta
            else:
                prediction = np.zeros(pred.sum())
            losses[lambda_index, fold] = float(np.square(centered_y[pred] - prediction).mean())

    cv_summary = one_standard_error_rule(losses, lambda_grid, fold_count=fold_count)
    result = feasible_post_lasso(centered_y, centered_x, lambda_value=cv_summary.lambda_value)

    print("Synthetic feasible post-lasso example")
    print(f"chosen lambda: {cv_summary.lambda_value:.4f}")
    print(f"selected columns: {np.flatnonzero(result.selected_mask).tolist()}")
    print(f"coefficients: {np.round(result.coefficients, 4).tolist()}")


if __name__ == "__main__":
    main()
