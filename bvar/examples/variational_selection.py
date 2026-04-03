"""Example use of the variational dynamic variable-selection models."""

from pathlib import Path

import numpy as np

from bvar import NumericTextLoader, VBDVSModel, VBVSModel


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    dataset = NumericTextLoader(
        path=repo_root / "matlab" / "VAR_VARIABLE_SELECTION" / "ydata.dat",
        start_date="1960-01-01",
        frequency="Q",
        prefix="macro",
    ).load()
    y = dataset.values[:, 0]
    x = np.column_stack([np.ones(dataset.values.shape[0]), dataset.values[:, :4]])

    vbdvs = VBDVSModel(protected_predictors=2, max_iter=50)
    vbvs = VBVSModel(protected_predictors=2, max_iter=50)

    vbdvs_result = vbdvs.fit_regression(y=y, x=x)
    vbvs_result = vbvs.fit_regression(y=y, x=x)

    print("VBDVS ELBO:", vbdvs_result.elbo)
    print("VBVS ELBO:", vbvs_result.elbo)


if __name__ == "__main__":
    main()
