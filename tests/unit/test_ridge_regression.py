"""Tests for ridge regression against known answers and scikit-learn."""

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from numpy.typing import NDArray
from sklearn.linear_model import Ridge as SklearnRidge

from mlscratch.linear_models import LinearRegression, RidgeRegression

Array = NDArray[np.float64]


def make_data(seed: int = 0, n: int = 200, d: int = 4) -> tuple[Array, Array]:
    """Return features on different scales and a noisy linear target."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, d)) * np.linspace(1.0, 3.0, d) + 5.0
    y = x @ rng.normal(size=d) + 2.0 + rng.normal(scale=0.5, size=n)
    return x, y


def test_matches_hand_calculation() -> None:
    x = np.array([[-1.0], [0.0], [1.0]])
    y = np.array([-2.0, 0.0, 2.0])
    # X^T X = 2 and X^T y = 4, so w = 4 / (2 + 2) = 1. Without a penalty, w = 2.
    model = RidgeRegression(alpha=2.0).fit(x, y)
    np.testing.assert_allclose(model.coef_, [1.0])


@pytest.mark.parametrize("alpha", [0.01, 1.0, 100.0])
def test_matches_scikit_learn(alpha: float) -> None:
    x, y = make_data()
    model = RidgeRegression(alpha=alpha).fit(x, y)
    reference = SklearnRidge(alpha=alpha).fit(x, y)
    np.testing.assert_allclose(model.coef_, reference.coef_, atol=1e-6)
    assert model.intercept_ == pytest.approx(reference.intercept_, abs=1e-6)
    np.testing.assert_allclose(model.predict(x), reference.predict(x), atol=1e-6)


def test_numerical_gradient_is_zero_at_the_solution() -> None:
    x, y = make_data()
    alpha = 10.0
    model = RidgeRegression(alpha=alpha).fit(x, y)

    def objective(w: Array) -> float:
        residual = y - x @ w - model.intercept_
        return float(residual @ residual + alpha * w @ w)

    step = 1e-4
    w = model.coef_
    gradient = [
        (objective(w + step * e) - objective(w - step * e)) / (2 * step)
        for e in np.eye(len(w))
    ]
    np.testing.assert_allclose(gradient, 0.0, atol=1e-4)


@settings(deadline=None, max_examples=50)
@given(seed=st.integers(0, 10_000))
def test_larger_alpha_gives_smaller_weights(seed: int) -> None:
    x, y = make_data(seed)
    norms = [
        float(np.linalg.norm(RidgeRegression(alpha=alpha).fit(x, y).coef_))
        for alpha in (0.1, 10.0, 1000.0)
    ]
    assert norms[0] > norms[1] > norms[2]


def test_duplicate_features_share_the_weight() -> None:
    rng = np.random.default_rng(0)
    feature = rng.normal(size=100)
    x = np.column_stack([feature, feature])
    model = RidgeRegression(alpha=1e-3).fit(x, 4.0 * feature)
    np.testing.assert_allclose(model.coef_, [2.0, 2.0], atol=1e-3)


def test_correlated_features_give_more_stable_weights_than_least_squares() -> None:
    rng = np.random.default_rng(0)
    first = rng.normal(size=100)
    x = np.column_stack([first, first + rng.normal(scale=0.01, size=100)])
    targets = [x.sum(axis=1) + rng.normal(size=100) for _ in range(50)]
    plain = np.array([LinearRegression().fit(x, y).coef_ for y in targets])
    ridge = np.array([RidgeRegression().fit(x, y).coef_ for y in targets])
    assert np.all(ridge.std(axis=0) < plain.std(axis=0) / 10)
    np.testing.assert_allclose(ridge.mean(axis=0), [1.0, 1.0], atol=0.1)


def test_intercept_is_not_penalised() -> None:
    x, y = make_data()
    base = RidgeRegression(alpha=100.0).fit(x, y)
    shifted = RidgeRegression(alpha=100.0).fit(x, y + 1000.0)
    assert np.linalg.norm(base.coef_) > 0.1
    np.testing.assert_allclose(shifted.coef_, base.coef_, atol=1e-8)
    assert shifted.intercept_ - base.intercept_ == pytest.approx(1000.0)


@pytest.mark.parametrize("alpha", [0.0, -1.0])
def test_rejects_alpha_that_is_not_positive(alpha: float) -> None:
    with pytest.raises(ValueError, match="alpha"):
        RidgeRegression(alpha=alpha)
