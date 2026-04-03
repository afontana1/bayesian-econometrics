from panel_var.config import ForecastConfig, GibbsSamplingConfig, PanelVARSpec
from panel_var.data.loaders import load_prior_forecasting_panel
from panel_var.experiments.pvar_prior import ForecastingExperiment, default_prior_estimators


def main() -> None:
    spec = PanelVARSpec(n_cross_sections=10, n_variables_per_section=3, lags=1)
    sampling = GibbsSamplingConfig(saved_draws=200, burn_in=100, seed=42)
    forecast = ForecastConfig(horizon=12, initial_window_fraction=0.6)
    estimators = default_prior_estimators(spec, sampling)
    y = load_prior_forecasting_panel(n_cross_sections=spec.n_cross_sections)
    summary = ForecastingExperiment(spec=spec, sampling=sampling, forecast=forecast, estimators=estimators).run(y)
    for name, msfe in summary.msfe.items():
        print(name, msfe.mean())


if __name__ == "__main__":
    main()
