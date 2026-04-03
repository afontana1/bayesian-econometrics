from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python" / "src"))

from shrinkage import BayesianLassoRegression


rng = np.random.default_rng(42)
t = 30
p = 40
x = rng.standard_normal((t, p))
beta_true = np.zeros(p)
beta_true[[0, 1, 3, 6]] = [0.9, 1.1, 0.7, 0.8]
y = x @ beta_true + 0.5 * rng.standard_normal(t)

model = BayesianLassoRegression(nsave=500, nburn=500, seed=42)
posterior = model.fit(x, y)
print("Posterior beta mean (first 10):")
print(np.round(posterior.beta_mean[:10], 4))
print("Posterior sigma2 mean:")
print(round(posterior.sigma2_mean, 4))
