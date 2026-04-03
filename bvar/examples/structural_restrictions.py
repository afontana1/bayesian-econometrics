"""Example sign-restricted structural BVAR run."""

from pathlib import Path

import numpy as np
import pandas as pd

from bvar import SignRestrictedSVARModel


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    data_path = repo_root / "matlab" / "BVAR_Structural_Restrictions" / "EMPIRICAL_PART_A" / "data" / "database.xlsx"
    y = pd.read_excel(data_path, header=None).iloc[:, :6].to_numpy(dtype=float)

    sign_restrictions = np.array(
        [
            [1, 1, -1, 1, 1],
            [-1, 1, -1, 1, 1],
            [np.nan, 1, 1, 1, 1],
            [np.nan, -1, np.nan, 1, 1],
            [1, np.nan, np.nan, -1, 1],
            [np.nan, np.nan, np.nan, np.nan, np.nan],
        ],
        dtype=float,
    )

    model = SignRestrictedSVARModel(lags=2, nhor=12, ngibbs=100, nburn=20, nthin=5)
    result = model.fit_structural(y=y, sign_restrictions=sign_restrictions)
    print("DIC:", result.dic)
    print("Median IRF shape:", result.irf_median.shape)


if __name__ == "__main__":
    main()
