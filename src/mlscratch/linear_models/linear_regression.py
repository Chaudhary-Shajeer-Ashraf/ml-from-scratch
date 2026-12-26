"""Ordinary least squares, solved in closed form or by gradient descent.

The derivation is in ``docs/derivations/linear-regression.md``.
"""

import warnings
from typing import Self

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]


def squared_loss(x: Array, y: Array, w: Array) -> float:
    """Return the loss ``||Xw - y||^2 / (2n)``."""
    residual = x @ w - y
    return float(residual @ residual) / (2 * len(y))


def squared_loss_gradient(x: Array, y: Array, w: Array) -> Array:
    """Return the gradient of the loss with respect to w, ``X^T (Xw - y) / n``."""
    gradient: Array = x.T @ (x @ w - y) / len(y)
    return gradient


class LinearRegression:
    """Linear regression with an intercept.

    Args:
        method: ``"normal"`` solves the normal equation; ``"gd"`` runs gradient descent.
        learning_rate: Gradient descent step size. By default it is ``1 / L``, where
            ``L`` is the largest eigenvalue of ``X^T X / n`` for centred features.
        max_iter: Maximum number of gradient descent steps.
        tol: Gradient descent stops when the gradient norm falls below this value.

    Attributes:
        coef_: Learned weights, one per feature.
        intercept_: Learned intercept.
        loss_history_: Loss before each gradient descent step (empty for ``"normal"``).
    """

    coef_: Array
    intercept_: float
    loss_history_: list[float]

    def __init__(
        self,
        method: str = "normal",
        learning_rate: float | None = None,
        max_iter: int = 10_000,
        tol: float = 1e-8,
    ) -> None:
        """Store the settings; see the class docstring."""
        if method not in ("normal", "gd"):
            raise ValueError(f"method must be 'normal' or 'gd', got {method!r}")
        self.method = method
        self.learning_rate = learning_rate
        self.max_iter = max_iter
        self.tol = tol

    def fit(self, x: Array, y: Array) -> Self:
        """Learn the weights from features of shape (n, d) and targets of shape (n,)."""
        if x.ndim != 2 or y.shape != (x.shape[0],):
            raise ValueError(
                f"expected shapes (n, d) and (n,), got {x.shape} and {y.shape}"
            )
        # Centring removes the intercept from the problem, so we solve for w alone.
        x_mean, y_mean = x.mean(axis=0), float(y.mean())
        x_centred, y_centred = x - x_mean, y - y_mean

        self.loss_history_ = []
        if self.method == "normal":
            self.coef_ = self._solve_normal_equation(x_centred, y_centred)
        else:
            self.coef_ = self._run_gradient_descent(x_centred, y_centred)
        self.intercept_ = y_mean - float(x_mean @ self.coef_)
        return self

    def predict(self, x: Array) -> Array:
        """Return predictions for features of shape (n, d)."""
        if not hasattr(self, "coef_"):
            raise RuntimeError("call fit before predict")
        predictions: Array = x @ self.coef_ + self.intercept_
        return predictions

    def _solve_normal_equation(self, x: Array, y: Array) -> Array:
        if np.linalg.matrix_rank(x) < x.shape[1]:
            raise ValueError(
                "features are linearly dependent, so there is no unique solution"
            )
        return np.asarray(np.linalg.solve(x.T @ x, x.T @ y), dtype=np.float64)

    def _run_gradient_descent(self, x: Array, y: Array) -> Array:
        step = self.learning_rate
        if step is None:
            step = 1.0 / float(np.linalg.eigvalsh(x.T @ x / len(y))[-1])

        w = np.zeros(x.shape[1])
        for _ in range(self.max_iter):
            loss = squared_loss(x, y, w)
            self.loss_history_.append(loss)
            if loss > 1e6 * (self.loss_history_[0] + 1.0):
                raise ValueError("gradient descent diverged; use a lower learning_rate")
            gradient = squared_loss_gradient(x, y, w)
            if np.linalg.norm(gradient) < self.tol:
                return w
            w = w - step * gradient
        warnings.warn(
            f"gradient descent did not converge in {self.max_iter} steps",
            RuntimeWarning,
            stacklevel=3,
        )
        return w
