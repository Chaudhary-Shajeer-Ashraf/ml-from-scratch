"""Softmax regression for two or more classes, trained by gradient descent.

The derivation is in ``docs/derivations/softmax-regression.md``.
"""

from typing import Self

import numpy as np

from mlscratch._validation import Array, check_training_data
from mlscratch.classification._gradient_descent import minimise


def _log_softmax(z: Array) -> Array:
    # Subtracting the largest score keeps exp from overflowing.
    shifted = z - z.max(axis=1, keepdims=True)
    result: Array = shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))
    return result


def softmax(z: Array) -> Array:
    """Turn each row of scores into probabilities that sum to one."""
    result: Array = np.exp(_log_softmax(z))
    return result


def cross_entropy(z: Array, targets: Array) -> float:
    """Return the mean negative log-likelihood given scores z.

    Args:
        z: Scores of shape (n, k).
        targets: One-hot labels of shape (n, k).
    """
    return -float(np.sum(targets * _log_softmax(z))) / len(z)


def cross_entropy_gradient(x: Array, targets: Array, w: Array) -> Array:
    """Return the gradient for scores ``XW``, ``X^T (softmax(XW) - targets) / n``.

    To include an intercept, pass features with a column of ones.
    """
    gradient: Array = x.T @ (softmax(x @ w) - targets) / len(x)
    return gradient


class SoftmaxRegression:
    """Softmax (multinomial logistic) regression with unpenalised intercepts.

    Minimises the mean cross-entropy plus ``alpha / 2`` times the sum of squared
    weights. Features should be on similar scales, for a fair penalty and faster
    training.

    Args:
        alpha: Penalty strength, zero or more.
        max_iter: Maximum number of gradient descent steps.
        tol: Training stops when the gradient norm falls below this value.

    Attributes:
        classes_: The k distinct labels, in sorted order.
        coef_: Learned weights of shape (k, d).
        intercept_: Learned intercepts of shape (k,).
        loss_history_: Objective before each gradient descent step.
    """

    classes_: Array
    coef_: Array
    intercept_: Array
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
        """Learn from features of shape (n, d) and class labels of shape (n,)."""
        check_training_data(x, y)
        self.classes_, class_index = np.unique(y, return_inverse=True)
        if len(self.classes_) < 2:
            raise ValueError("labels must contain at least two classes")
        targets = np.eye(len(self.classes_))[class_index]

        # Centring speeds up training. The intercept absorbs the shift.
        x_mean = x.mean(axis=0)
        design = np.column_stack([x - x_mean, np.ones(len(y))])
        # The last row holds the intercepts, which have no penalty.
        penalty = np.full((design.shape[1], 1), self.alpha)
        penalty[-1] = 0.0
        # The curvature is at most L, so a step of 1 / L never increases the objective.
        largest_eigenvalue = float(np.linalg.eigvalsh(design.T @ design / len(y))[-1])

        w, self.loss_history_ = minimise(
            objective=lambda w: (
                cross_entropy(design @ w, targets) + float(np.sum(penalty * w**2)) / 2
            ),
            gradient=lambda w: cross_entropy_gradient(design, targets, w) + penalty * w,
            start=np.zeros((design.shape[1], len(self.classes_))),
            step=1.0 / (largest_eigenvalue / 2 + self.alpha),
            max_iter=self.max_iter,
            tol=self.tol,
        )
        self.coef_ = w[:-1].T
        self.intercept_ = w[-1] - self.coef_ @ x_mean
        return self

    def predict_proba(self, x: Array) -> Array:
        """Return class probabilities of shape (n, k), in the order of ``classes_``."""
        if not hasattr(self, "coef_"):
            raise RuntimeError("call fit before predicting")
        return softmax(x @ self.coef_.T + self.intercept_)

    def predict(self, x: Array) -> Array:
        """Return the most probable class for each row."""
        most_probable = np.argmax(self.predict_proba(x), axis=1)
        labels: Array = self.classes_[most_probable]
        return labels
