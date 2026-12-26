"""Tests for the training data checks, applied to every supervised model."""

import numpy as np
import pytest

from mlscratch.classification import LogisticRegression, SoftmaxRegression
from mlscratch.linear_models import LassoRegression, LinearRegression, RidgeRegression

MODELS = [
    LinearRegression,
    RidgeRegression,
    LassoRegression,
    LogisticRegression,
    SoftmaxRegression,
]


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("bad_value", [np.nan, np.inf])
@pytest.mark.parametrize("place", ["x", "y"])
def test_fit_rejects_values_that_are_not_finite(
    model: type, bad_value: float, place: str
) -> None:
    x = np.array([[0.0], [1.0], [2.0], [4.0]])
    y = np.array([0.0, 1.0, 0.0, 1.0])
    if place == "x":
        x[0, 0] = bad_value
    else:
        y[0] = bad_value
    with pytest.raises(ValueError, match="NaN or infinite"):
        model().fit(x, y)


@pytest.mark.parametrize("model", MODELS)
def test_fit_rejects_empty_data(model: type) -> None:
    with pytest.raises(ValueError, match="empty"):
        model().fit(np.ones((0, 2)), np.ones(0))
