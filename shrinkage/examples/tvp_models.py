from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python" / "src"))

from shrinkage import KR1TVPRegression, TVPLassoRegression


rng = np.random.default_rng(7)
t = 12
p = 2
x = rng.standard_normal((t, p))
beta_t = np.cumsum(0.05 * rng.standard_normal((t, p)), axis=0)
y = np.sum(x * beta_t, axis=1) + 0.2 * rng.standard_normal(t)

lasso_fit = TVPLassoRegression(lambda_grid=np.logspace(-4, -2, 4)).fit(y, x)
kr1_fit = KR1TVPRegression(ngibbs=5, nburn=2, seed=7).fit(y, x)

print("TVP lasso beta mean shape:", lasso_fit.beta_mean.shape)
print("KR1 beta mean shape:", kr1_fit.beta_mean.shape)
print("KR1 sigma mean first 5:", np.round(kr1_fit.sigma_mean[:5], 4))
