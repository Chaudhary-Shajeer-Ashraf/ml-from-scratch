"""Show that ridge regression gives stable weights when features are correlated."""

import numpy as np
from sklearn.linear_model import Ridge as SklearnRidge

from mlscratch.linear_models import LinearRegression, RidgeRegression


def main() -> None:
    """Fit both models on five noisy versions of the same data."""
    rng = np.random.default_rng(42)
    first = rng.normal(size=100)
    second = first + rng.normal(scale=0.01, size=100)
    x = np.column_stack([first, second])

    print("The two features are almost identical. The true weights are 1 and 1.\n")
    print(f"{'':10}{'Least squares':>20}{'Ridge':>20}{'scikit-learn Ridge':>22}")
    for trial in range(1, 6):
        y = first + second + rng.normal(size=100)
        plain = LinearRegression().fit(x, y).coef_
        ridge = RidgeRegression(alpha=1.0).fit(x, y).coef_
        reference = SklearnRidge(alpha=1.0).fit(x, y).coef_
        print(
            f"Trial {trial:<4}"
            f"{plain[0]:10.3f}{plain[1]:10.3f}"
            f"{ridge[0]:10.3f}{ridge[1]:10.3f}"
            f"{reference[0]:12.3f}{reference[1]:10.3f}"
        )


if __name__ == "__main__":
    main()
