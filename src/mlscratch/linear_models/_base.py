"""Behaviour shared by all linear regression models."""

from abc import ABC, abstractmethod
from typing import Self

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]


class LinearModel(ABC):
    """A model that predicts ``Xw + b``. Subclasses decide how to find w.

    Attributes:
        coef_: Learned weights, one per feature.
        intercept_: Learned intercept.
    """

    coef_: Array
    intercept_: float

    def fit(self, x: Array, y: Array) -> Self:
        """Learn the weights from features of shape (n, d) and targets of shape (n,)."""
        if x.ndim != 2 or y.shape != (x.shape[0],):
            raise ValueError(
                f"expected shapes (n, d) and (n,), got {x.shape} and {y.shape}"
            )
        # Centring removes the intercept from the problem, so we solve for w alone.
        x_mean, y_mean = x.mean(axis=0), float(y.mean())
        self.coef_ = self._solve(x - x_mean, y - y_mean)
        self.intercept_ = y_mean - float(x_mean @ self.coef_)
        return self

    def predict(self, x: Array) -> Array:
        """Return predictions for features of shape (n, d)."""
        if not hasattr(self, "coef_"):
            raise RuntimeError("call fit before predict")
        predictions: Array = x @ self.coef_ + self.intercept_
        return predictions

    @abstractmethod
    def _solve(self, x: Array, y: Array) -> Array:
        """Return the weights for centred features and targets."""
