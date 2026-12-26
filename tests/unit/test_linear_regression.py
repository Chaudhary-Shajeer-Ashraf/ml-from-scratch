"""Tests for linear regression against known answers and scikit-learn."""

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from numpy.typing import NDArray
from sklearn.linear_model import LinearRegression as SklearnLinearRegression

from mlscratch.linear_models import (
    LinearRegression,
    squared_loss,
    squared_loss_gradient,
)

Array = NDArray[np.float64]


def make_data(seed: int = 0, n: int = 200, d: int = 4) -> tuple[Array, Array]:
    """Return features on different scales and a noisy linear target."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, d)) * np.linspace(1.0, 3.0, d) + 5.0
    y = x @ rng.normal(size=d) + 2.0 + rng.normal(scale=0.5, size=n)
    return x, y


def test_loss_matches_hand_calculation() -> None:
    x = np.array([[1.0], [2.0]])
    y = np.array([1.0, 0.0])
    # Residuals are 0 and 2, so the loss is (0 + 4) / (2 * 2).
    assert squared_loss(x, y, np.array([1.0])) == pytest.approx(1.0)


def test_gradient_matches_finite_differences() -> None:
    x, y = make_data()
    w = np.array([0.5, -1.0, 2.0, 0.0])
    step = 1e-5
    numeric = np.array(
        [
            (squared_loss(x, y, w + step * e) - squared_loss(x, y, w - step * e))
            / (2 * step)
            for e in np.eye(4)
        ]
    )
    analytic = squared_loss_gradient(x, y, w)
    error = np.linalg.norm(analytic - numeric) / np.linalg.norm(analytic + numeric)
    assert error < 1e-6


def test_normal_equation_recovers_exact_line() -> None:
    x = np.array([[0.0], [1.0], [2.0]])
    model = LinearRegression().fit(x, np.array([1.0, 3.0, 5.0]))
    np.testing.assert_allclose(model.coef_, [2.0])
    assert model.intercept_ == pytest.approx(1.0)


@pytest.mark.parametrize("method", ["normal", "gd"])
def test_matches_scikit_learn(method: str) -> None:
    x, y = make_data()
    model = LinearRegression(method=method).fit(x, y)
    reference = SklearnLinearRegression().fit(x, y)
    np.testing.assert_allclose(model.coef_, reference.coef_, atol=1e-6)
    assert model.intercept_ == pytest.approx(reference.intercept_, abs=1e-6)
    np.testing.assert_allclose(model.predict(x), reference.predict(x), atol=1e-6)


@settings(deadline=None, max_examples=50)
@given(seed=st.integers(0, 10_000))
def test_residuals_are_orthogonal_to_features(seed: int) -> None:
    x, y = make_data(seed)
    residuals = y - LinearRegression().fit(x, y).predict(x)
    np.testing.assert_allclose(x.T @ residuals / len(y), 0.0, atol=1e-8)


@settings(deadline=None, max_examples=50)
@given(seed=st.integers(0, 10_000))
def test_gradient_descent_loss_never_increases(seed: int) -> None:
    x, y = make_data(seed)
    losses = np.array(LinearRegression(method="gd").fit(x, y).loss_history_)
    assert len(losses) > 1
    assert np.all(np.diff(losses) <= 1e-12)


def test_gradient_descent_warns_when_not_converged() -> None:
    x, y = make_data()
    with pytest.warns(RuntimeWarning, match="did not converge"):
        LinearRegression(method="gd", max_iter=1).fit(x, y)


def test_gradient_descent_reports_divergence() -> None:
    x, y = make_data()
    with pytest.raises(ValueError, match="diverged"):
        LinearRegression(method="gd", learning_rate=100.0).fit(x, y)


def test_gradient_descent_rejects_constant_features() -> None:
    with pytest.raises(ValueError, match="constant"):
        LinearRegression(method="gd").fit(np.ones((3, 2)), np.arange(3.0))


def test_normal_equation_rejects_dependent_features() -> None:
    x, y = make_data()
    x = np.column_stack([x, 2.0 * x[:, 0]])
    with pytest.raises(ValueError, match="linearly dependent"):
        LinearRegression().fit(x, y)


def test_rejects_mismatched_shapes() -> None:
    with pytest.raises(ValueError, match="shape"):
        LinearRegression().fit(np.ones((3, 1)), np.ones(2))


def test_rejects_unknown_method() -> None:
    with pytest.raises(ValueError, match="method"):
        LinearRegression(method="magic")


def test_predict_requires_fit() -> None:
    with pytest.raises(RuntimeError, match="fit"):
        LinearRegression().predict(np.ones((1, 1)))
