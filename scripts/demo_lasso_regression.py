"""Show that lasso regression sets the weights of irrelevant features to zero."""

import numpy as np
from sklearn.linear_model import Lasso as SklearnLasso

from mlscratch.linear_models import (
    LassoRegression,
    LinearRegression,
    RidgeRegression,
)

TRUE_WEIGHTS = np.array([3.0, 0.0, -2.0, 0.0, 0.0, 1.0])


def main() -> None:
    """Fit all models and print their weights, then vary the lasso penalty."""
    rng = np.random.default_rng(42)
    x = rng.normal(size=(200, 6))
    y = x @ TRUE_WEIGHTS + rng.normal(size=200)

    print(f"{'':20}" + "".join(f"{f'w{j}':>9}" for j in range(1, 7)))
    for name, weights in [
        ("True values", TRUE_WEIGHTS),
        ("Least squares", LinearRegression().fit(x, y).coef_),
        ("Ridge", RidgeRegression(alpha=10.0).fit(x, y).coef_),
        ("Lasso", LassoRegression(alpha=0.2).fit(x, y).coef_),
        ("scikit-learn Lasso", SklearnLasso(alpha=0.2, tol=1e-10).fit(x, y).coef_),
    ]:
        # Adding 0.0 turns -0.0 into 0.0 for display.
        print(f"{name:20}" + "".join(f"{w + 0.0:9.4f}" for w in weights))

    print("\nA larger alpha keeps fewer features:")
    for alpha in (0.01, 0.2, 1.5, 4.0):
        kept = np.count_nonzero(LassoRegression(alpha=alpha).fit(x, y).coef_)
        print(f"  alpha = {alpha:<5} features kept: {kept} of 6")


if __name__ == "__main__":
    main()
