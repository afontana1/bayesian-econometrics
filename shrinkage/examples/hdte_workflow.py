from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python" / "src"))

from shrinkage import HDTESimulationConfig, run_hdte_comparison


result = run_hdte_comparison(
    HDTESimulationConfig(n=24, p=16, q=0.5, seed=42),
    lambdas=np.logspace(-2, 0, 8),
    folds=3,
)
print("Estimated treatment effects:")
for name, value in result.treatment_effects.items():
    print(name, round(value, 4))
print("Double post-selection interval:")
print(tuple(round(v, 4) for v in result.intervals["double_post_selection"]))
