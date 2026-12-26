"""Linear, ridge and lasso regression (milestone M2)."""

from mlscratch.linear_models.linear_regression import (
    LinearRegression,
    squared_loss,
    squared_loss_gradient,
)
from mlscratch.linear_models.ridge_regression import RidgeRegression

__all__ = [
    "LinearRegression",
    "RidgeRegression",
    "squared_loss",
    "squared_loss_gradient",
]
