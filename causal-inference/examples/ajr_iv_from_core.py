from __future__ import annotations

import numpy as np

from _bootstrap import add_python_root_to_path

add_python_root_to_path()

from causal_inference.core.datasets import load_ajr_dataset
from causal_inference.core.design import two_stage_least_squares
from causal_inference.core.inference import heteroskedastic_se


def main() -> None:
    data = load_ajr_dataset().data

    outcome = data["GDP"]
    endogenous = data["Exprop"]
    instrument = np.log(data["Mort"])
    controls = data["Latitude"].reshape(-1, 1)
    instruments = np.column_stack([instrument, controls, np.ones(data.shape[0])])

    result = two_stage_least_squares(
        outcome=outcome,
        endogenous=endogenous,
        instruments=instruments,
        se_function=heteroskedastic_se,
    )

    print("2SLS estimate from AJR data")
    print(f"second stage beta: {result.beta:.4f}")
    print(f"second stage se:   {result.standard_error:.4f}")
    print(f"first stage beta:  {result.first_stage_beta:.4f}")
    print(f"first stage se:    {result.first_stage_standard_error:.4f}")


if __name__ == "__main__":
    main()
