"""Compare our linear regression with scikit-learn on data with known weights."""

import numpy as np
from sklearn.linear_model import LinearRegression as SklearnLinearRegression

from mlscratch.linear_models import LinearRegression

TRUE_WEIGHTS = np.array([3.0, -2.0, 0.5])
TRUE_INTERCEPT = 4.0


def main() -> None:
    """Fit all three models and print what they learned."""
    rng = np.random.default_rng(42)
    x = rng.normal(size=(500, 3))
    y = x @ TRUE_WEIGHTS + TRUE_INTERCEPT + rng.normal(scale=0.3, size=500)

    normal = LinearRegression(method="normal").fit(x, y)
    descent = LinearRegression(method="gd").fit(x, y)
    reference = SklearnLinearRegression().fit(x, y)

    print(f"{'':18}{'w1':>10}{'w2':>10}{'w3':>10}{'intercept':>12}")
    for name, weights, intercept in [
        ("True values", TRUE_WEIGHTS, TRUE_INTERCEPT),
        ("Normal equation", normal.coef_, normal.intercept_),
        ("Gradient descent", descent.coef_, descent.intercept_),
        ("scikit-learn", reference.coef_, reference.intercept_),
    ]:
        numbers = "".join(f"{w:10.5f}" for w in weights)
        print(f"{name:18}{numbers}{intercept:12.5f}")

    history = descent.loss_history_
    print(f"\nGradient descent steps: {len(history) - 1}")
    print(f"Loss: {history[0]:.5f} at the start, {history[-1]:.5f} at the end")


if __name__ == "__main__":
    main()
