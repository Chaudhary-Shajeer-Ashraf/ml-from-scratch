"""Ordinary least squares, solved in closed form or by gradient descent.

The derivation is in ``docs/derivations/linear-regression.md``.
"""

import warnings

import numpy as np

from mlscratch._validation import Array
from mlscratch.linear_models._base import LinearModel


def squared_loss(x: Array, y: Array, w: Array) -> float:
    """Return the loss ``||Xw - y||^2 / (2n)``."""
    residual = x @ w - y
    return float(residual @ residual) / (2 * len(y))


def squared_loss_gradient(x: Array, y: Array, w: Array) -> Array:
    """Return the gradient of the loss with respect to w, ``X^T (Xw - y) / n``."""
    gradient: Array = x.T @ (x @ w - y) / len(y)
    return gradient


class LinearRegression(LinearModel):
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

    def _solve(self, x: Array, y: Array) -> Array:
        self.loss_history_ = []
        if self.method == "normal":
            return self._solve_normal_equation(x, y)
        return self._run_gradient_descent(x, y)

    def _solve_normal_equation(self, x: Array, y: Array) -> Array:
        if np.linalg.matrix_rank(x) < x.shape[1]:
            raise ValueError(
                "features are linearly dependent, so there is no unique solution"
            )
        return np.asarray(np.linalg.solve(x.T @ x, x.T @ y), dtype=np.float64)

    def _run_gradient_descent(self, x: Array, y: Array) -> Array:
        step = self.learning_rate
        if step is None:
            largest_eigenvalue = float(np.linalg.eigvalsh(x.T @ x / len(y))[-1])
            if largest_eigenvalue == 0.0:
                raise ValueError("every feature is constant, so nothing can be learned")
            step = 1.0 / largest_eigenvalue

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
            stacklevel=4,
        )
        return w
