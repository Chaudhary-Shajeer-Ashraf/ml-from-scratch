"""Logistic regression for two classes, trained by gradient descent.

The derivation is in ``docs/derivations/logistic-regression.md``.
"""

import warnings
from typing import Self

import numpy as np

from mlscratch._validation import Array, check_shapes


def sigmoid(z: Array) -> Array:
    """Return ``1 / (1 + exp(-z))`` without overflow for large negative z."""
    exp_negative = np.exp(-np.abs(z))
    result: Array = np.where(z >= 0, 1.0, exp_negative) / (1.0 + exp_negative)
    return result


def log_loss(z: Array, y: Array) -> float:
    """Return the mean negative log-likelihood of labels y given scores z.

    Uses ``log(1 + exp(z)) - y * z``, which stays finite for extreme scores.
    """
    return float(np.mean(np.logaddexp(0.0, z) - y * z))


def log_loss_gradient(x: Array, y: Array, w: Array) -> Array:
    """Return the gradient of the loss for scores ``Xw``, ``X^T (sigmoid(Xw) - y) / n``.

    To include an intercept, pass features with a column of ones.
    """
    gradient: Array = x.T @ (sigmoid(x @ w) - y) / len(y)
    return gradient


class LogisticRegression:
    """Logistic regression with an unpenalised intercept.

    Minimises the mean log loss plus ``alpha / 2 * ||w||^2``. Features should usually be
    standardised, for a fair penalty and faster training.

    Args:
        alpha: Penalty strength, zero or more. With zero, the weights grow without limit
            when a line separates the classes perfectly.
        max_iter: Maximum number of gradient descent steps.
        tol: Training stops when the gradient norm falls below this value.

    Attributes:
        coef_: Learned weights, one per feature.
        intercept_: Learned intercept.
        loss_history_: Objective before each gradient descent step.
    """

    coef_: Array
    intercept_: float
    loss_history_: list[float]

    def __init__(
        self, alpha: float = 0.01, max_iter: int = 50_000, tol: float = 1e-7
    ) -> None:
        """Store the settings; see the class docstring."""
        if alpha < 0:
            raise ValueError(f"alpha must not be negative, got {alpha}")
        self.alpha = alpha
        self.max_iter = max_iter
        self.tol = tol

    def fit(self, x: Array, y: Array) -> Self:
        """Learn from features of shape (n, d) and labels 0 and 1 of shape (n,)."""
        check_shapes(x, y)
        if not np.array_equal(np.unique(y), [0, 1]):
            raise ValueError("labels must be 0 and 1, and both must be present")

        design = np.column_stack([x, np.ones(len(y))])
        # The intercept is the last weight and has no penalty.
        penalty = np.full(design.shape[1], self.alpha)
        penalty[-1] = 0.0
        # The curvature is at most L, so a step of 1 / L never increases the objective.
        largest_eigenvalue = float(np.linalg.eigvalsh(design.T @ design / len(y))[-1])
        step = 1.0 / (largest_eigenvalue / 4 + self.alpha)

        w = np.zeros(design.shape[1])
        self.loss_history_ = []
        for _ in range(self.max_iter):
            objective = log_loss(design @ w, y) + float(penalty @ w**2) / 2
            self.loss_history_.append(objective)
            gradient = log_loss_gradient(design, y, w) + penalty * w
            if np.linalg.norm(gradient) < self.tol:
                break
            w = w - step * gradient
        else:
            warnings.warn(
                f"gradient descent did not converge in {self.max_iter} steps",
                RuntimeWarning,
                stacklevel=2,
            )
        self.coef_ = w[:-1]
        self.intercept_ = float(w[-1])
        return self

    def predict_proba(self, x: Array) -> Array:
        """Return the probability of class 1 for each row."""
        if not hasattr(self, "coef_"):
            raise RuntimeError("call fit before predicting")
        return sigmoid(x @ self.coef_ + self.intercept_)

    def predict(self, x: Array) -> Array:
        """Return class 1 where its probability is at least 0.5, otherwise class 0."""
        return (self.predict_proba(x) >= 0.5).astype(np.float64)
