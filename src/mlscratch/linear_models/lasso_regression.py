"""Lasso regression: least squares with a penalty that sets weights to zero.

The derivation is in ``docs/derivations/lasso-regression.md``.
"""

import warnings

import numpy as np

from mlscratch._validation import Array
from mlscratch.linear_models._base import LinearModel


def soft_threshold(value: float, threshold: float) -> float:
    """Move value towards zero by threshold, stopping at exactly zero."""
    if value > threshold:
        return value - threshold
    if value < -threshold:
        return value + threshold
    return 0.0


class LassoRegression(LinearModel):
    """Lasso regression with an unpenalised intercept, solved by coordinate descent.

    Minimises ``||y - Xw - b||^2 / (2n) + alpha * ||w||_1``, the same objective as
    scikit-learn. The penalty depends on the scale of each feature, so features should
    usually be standardised first.

    Args:
        alpha: Penalty strength. Must be positive. Larger values give more zero weights.
        max_iter: Maximum number of passes over all features.
        tol: Training stops when no weight changes by more than this in one pass.

    Attributes:
        coef_: Learned weights, one per feature.
        intercept_: Learned intercept.
        loss_history_: Objective at the start and after each pass.
    """

    loss_history_: list[float]

    def __init__(
        self, alpha: float = 1.0, max_iter: int = 10_000, tol: float = 1e-10
    ) -> None:
        """Store the settings; see the class docstring."""
        if alpha <= 0:
            raise ValueError(f"alpha must be positive, got {alpha}")
        self.alpha = alpha
        self.max_iter = max_iter
        self.tol = tol

    def _solve(self, x: Array, y: Array) -> Array:
        n, d = x.shape
        w = np.zeros(d)
        residual = y.copy()  # Always equal to y - Xw.
        mean_squares = (x**2).sum(axis=0) / n
        self.loss_history_ = [self._objective(residual, w)]

        for _ in range(self.max_iter):
            largest_change = 0.0
            for j in range(d):
                if mean_squares[j] == 0.0:
                    continue  # A constant feature carries no information.
                old = float(w[j])
                # Correlation of feature j with the residual that ignores feature j.
                rho = float(x[:, j] @ residual) / n + float(mean_squares[j]) * old
                new = soft_threshold(rho, self.alpha) / float(mean_squares[j])
                residual -= (new - old) * x[:, j]
                w[j] = new
                largest_change = max(largest_change, abs(new - old))
            self.loss_history_.append(self._objective(residual, w))
            if largest_change <= self.tol:
                return w
        warnings.warn(
            f"coordinate descent did not converge in {self.max_iter} passes",
            RuntimeWarning,
            stacklevel=3,
        )
        return w

    def _objective(self, residual: Array, w: Array) -> float:
        squared_error = float(residual @ residual) / (2 * len(residual))
        return squared_error + self.alpha * float(np.abs(w).sum())
