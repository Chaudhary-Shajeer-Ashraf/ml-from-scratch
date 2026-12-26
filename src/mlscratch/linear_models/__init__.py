"""Linear, ridge and lasso regression (milestone M2)."""

from mlscratch.linear_models.lasso_regression import LassoRegression, soft_threshold
from mlscratch.linear_models.linear_regression import (
    LinearRegression,
    squared_loss,
    squared_loss_gradient,
)
from mlscratch.linear_models.ridge_regression import RidgeRegression

__all__ = [
    "LassoRegression",
    "LinearRegression",
    "RidgeRegression",
    "soft_threshold",
    "squared_loss",
    "squared_loss_gradient",
]
