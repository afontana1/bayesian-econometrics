from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from bqr import BayesianQuantileRegression, BQRConfig, load_dataset, prepare_regression_data


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the refactored Bayesian quantile regression port.",
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "matlab" / "data" / "ALL_DATA.xlsx",
        help="Path to the input data file. The workbook loader is the default path.",
    )
    parser.add_argument("--nsave", type=int, default=2000)
    parser.add_argument("--nburn", type=int, default=2000)
    parser.add_argument("--lags", type=int, default=2)
    parser.add_argument("--nfore", type=int, default=1)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional .npz output path for full machine-readable posterior arrays.",
    )
    parser.add_argument(
        "--csv-output",
        type=Path,
        default=Path(__file__).resolve().parent / "output" / "posterior_mean_coefficients.csv",
        help="Human-readable CSV output for posterior mean coefficients by quantile.",
    )
    parser.add_argument(
        "--plot-output",
        type=Path,
        default=None,
        help="Optional SVG bar chart of the median-quantile posterior mean coefficients.",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    config = BQRConfig(
        nsave=args.nsave,
        nburn=args.nburn,
        lags=args.lags,
        nfore=args.nfore,
        seed=args.seed,
    )

    dataset = load_dataset(args.data)
    regression_data = prepare_regression_data(dataset, config)
    result = BayesianQuantileRegression(config).fit(regression_data)

    posterior_mean = result.posterior_mean
    print(f"data_source={dataset.source_path}")
    print(f"response={result.response_name}")
    print(f"observations={regression_data.y.shape[0]}")
    print(f"predictors={regression_data.x.shape[1]}")
    print(f"quantiles={','.join(f'{q:.2f}' for q in result.quantiles)}")
    print("posterior_mean_beta_shape=" f"{posterior_mean.shape}")
    print("median_quantile_coefficients:")
    median_idx = int(np.argmin(np.abs(result.quantiles - 0.50)))
    for name, value in zip(result.feature_names, posterior_mean[:, median_idx], strict=True):
        print(f"  {name}: {value:.6f}")

    write_coefficients_csv(args.csv_output, result.feature_names, result.quantiles, posterior_mean)
    print(f"saved_csv={args.csv_output}")

    if args.plot_output is not None:
        write_median_svg_plot(
            args.plot_output,
            result.feature_names,
            posterior_mean[:, median_idx],
            title=f"{result.response_name} median-quantile coefficients",
        )
        print(f"saved_plot={args.plot_output}")

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            args.output,
            beta_draws=result.beta_draws,
            posterior_mean=posterior_mean,
            quantiles=result.quantiles,
            feature_names=np.asarray(result.feature_names, dtype=object),
            response_name=result.response_name,
            response_dates=np.asarray(result.response_dates, dtype=object),
        )
        print(f"saved_output={args.output}")


def write_coefficients_csv(
    path: Path,
    feature_names: tuple[str, ...],
    quantiles: np.ndarray,
    posterior_mean: np.ndarray,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    header = ["feature", *[f"q{int(round(q * 100)):02d}" for q in quantiles]]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        for feature_idx, feature_name in enumerate(feature_names):
            row = [feature_name, *posterior_mean[feature_idx, :].tolist()]
            writer.writerow(row)


def write_median_svg_plot(
    path: Path,
    feature_names: tuple[str, ...],
    values: np.ndarray,
    title: str,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    width = 1200
    height = 700
    left = 140
    right = 40
    top = 70
    bottom = 60
    plot_width = width - left - right
    plot_height = height - top - bottom

    values = np.asarray(values, dtype=float)
    max_abs = max(float(np.max(np.abs(values))), 1.0e-8)
    zero_x = left + plot_width / 2.0
    scale = (plot_width / 2.0 - 20.0) / max_abs
    bar_height = plot_height / max(len(feature_names), 1)

    rows: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white" />',
        f'<text x="{width / 2:.1f}" y="34" text-anchor="middle" font-family="Arial, sans-serif" font-size="24">{escape_xml(title)}</text>',
        f'<line x1="{zero_x:.2f}" y1="{top}" x2="{zero_x:.2f}" y2="{height - bottom}" stroke="#444" stroke-width="1.5" />',
    ]

    tick_values = np.linspace(-max_abs, max_abs, 5)
    for tick in tick_values:
        x = zero_x + tick * scale
        rows.append(
            f'<line x1="{x:.2f}" y1="{top}" x2="{x:.2f}" y2="{height - bottom}" stroke="#e0e0e0" stroke-width="1" />'
        )
        rows.append(
            f'<text x="{x:.2f}" y="{height - bottom + 24}" text-anchor="middle" font-family="Arial, sans-serif" font-size="12">{tick:.2f}</text>'
        )

    for idx, (name, value) in enumerate(zip(feature_names, values, strict=True)):
        y = top + idx * bar_height + 4.0
        bar_y = y
        bar_h = max(bar_height - 8.0, 2.0)
        bar_w = abs(value) * scale
        bar_x = zero_x if value >= 0 else zero_x - bar_w
        color = "#1f77b4" if value >= 0 else "#d62728"

        rows.append(
            f'<rect x="{bar_x:.2f}" y="{bar_y:.2f}" width="{bar_w:.2f}" height="{bar_h:.2f}" fill="{color}" opacity="0.9" />'
        )
        rows.append(
            f'<text x="{left - 10}" y="{bar_y + bar_h / 2 + 4:.2f}" text-anchor="end" font-family="Arial, sans-serif" font-size="12">{escape_xml(name)}</text>'
        )
        text_x = bar_x + bar_w + 6.0 if value >= 0 else bar_x - 6.0
        anchor = "start" if value >= 0 else "end"
        rows.append(
            f'<text x="{text_x:.2f}" y="{bar_y + bar_h / 2 + 4:.2f}" text-anchor="{anchor}" font-family="Arial, sans-serif" font-size="12">{value:.4f}</text>'
        )

    rows.append("</svg>")
    path.write_text("\n".join(rows), encoding="utf-8")


def escape_xml(value: str) -> str:
    return (
        value.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
        .replace("'", "&apos;")
    )


if __name__ == "__main__":
    main()
