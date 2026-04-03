import numpy as np

from panel_var.core.design import create_ksi_dps, create_rhs
from panel_var.core.simulation import simulate_tvp_panel_var
from panel_var.estimators.tvp import PVARKalmanFilter


def main() -> None:
    n = 3
    g = 2
    p = 1
    m = n * g
    beta0 = np.zeros((m * p, m))
    y, _ = simulate_tvp_panel_var(periods=50, dimension=m, lags=p, beta0=beta0, sigma=np.eye(m), seed=7)
    ylag = np.zeros((y.shape[0], m * p))
    ylag[1:, :m] = y[:-1, :]
    x_t, _ = create_rhs(ylag[p:, :], m, p, y.shape[0])
    ksi_all, _ = create_ksi_dps(n, g, p, 1)
    result = PVARKalmanFilter().fit(
        y_t=y[p:, :],
        x_t=x_t,
        n_cross_sections=n,
        n_variables_per_section=g,
        dimension=m,
        periods=y.shape[0] - p,
        ksi_all=ksi_all,
        sigma_canova=0.01,
        lambda_factor=0.99,
        kappa=0.95,
    )
    print(result.predictive_likelihood)


if __name__ == "__main__":
    main()
