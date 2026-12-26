"""Tests for lasso regression against known answers and scikit-learn."""

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from numpy.typing import NDArray
from sklearn.linear_model import Lasso as SklearnLasso

from mlscratch.linear_models import LassoRegression, soft_threshold

Array = NDArray[np.float64]

TRUE_WEIGHTS = np.array([3.0, 0.0, -2.0, 0.0, 0.0])


def make_data(seed: int = 0, n: int = 200) -> tuple[Array, Array]:
    """Return data where only the first and third features matter."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 5)) + 5.0
    y = x @ TRUE_WEIGHTS + 2.0 + rng.normal(scale=0.5, size=n)
    return x, y


@pytest.mark.parametrize(
    ("value", "expected"), [(3.0, 2.0), (-3.0, -2.0), (0.5, 0.0), (-0.5, 0.0)]
)
def test_soft_threshold(value: float, expected: float) -> None:
    assert soft_threshold(value, 1.0) == expected


def test_matches_hand_calculation() -> None:
    x = np.array([[-1.0], [1.0]])
    y = np.array([-2.0, 2.0])
    # X^T y / n = 2 and X^T X / n = 1, so w = (2 - 0.5) / 1 = 1.5.
    model = LassoRegression(alpha=0.5).fit(x, y)
    np.testing.assert_allclose(model.coef_, [1.5])


@pytest.mark.parametrize("alpha", [0.01, 0.1, 1.0])
def test_matches_scikit_learn(alpha: float) -> None:
    x, y = make_data()
    model = LassoRegression(alpha=alpha).fit(x, y)
    reference = SklearnLasso(alpha=alpha, tol=1e-12, max_iter=100_000).fit(x, y)
    np.testing.assert_allclose(model.coef_, reference.coef_, atol=1e-6)
    assert model.intercept_ == pytest.approx(reference.intercept_, abs=1e-6)


def test_sets_irrelevant_weights_to_exactly_zero() -> None:
    x, y = make_data()
    model = LassoRegression(alpha=0.2).fit(x, y)
    np.testing.assert_array_equal(model.coef_ != 0.0, TRUE_WEIGHTS != 0.0)


@settings(deadline=None, max_examples=50)
@given(seed=st.integers(0, 10_000), alpha=st.floats(0.01, 2.0))
def test_solution_satisfies_optimality_conditions(seed: int, alpha: float) -> None:
    x, y = make_data(seed)
    model = LassoRegression(alpha=alpha).fit(x, y)
    centred = x - x.mean(axis=0)
    correlation = centred.T @ (y - model.predict(x)) / len(y)
    active = model.coef_ != 0.0
    np.testing.assert_allclose(
        correlation[active], alpha * np.sign(model.coef_[active]), atol=1e-6
    )
    assert np.all(np.abs(correlation[~active]) <= alpha + 1e-6)


@pytest.mark.parametrize(("factor", "all_zero"), [(1.001, True), (0.999, False)])
def test_all_weights_are_zero_only_above_the_critical_alpha(
    factor: float, all_zero: bool
) -> None:
    x, y = make_data()
    critical = np.max(np.abs((x - x.mean(axis=0)).T @ (y - y.mean()))) / len(y)
    model = LassoRegression(alpha=factor * critical).fit(x, y)
    assert bool(np.all(model.coef_ == 0.0)) is all_zero


@settings(deadline=None, max_examples=50)
@given(seed=st.integers(0, 10_000))
def test_objective_never_increases(seed: int) -> None:
    x, y = make_data(seed)
    objective = np.array(LassoRegression(alpha=0.1).fit(x, y).loss_history_)
    assert len(objective) > 1
    assert np.all(np.diff(objective) <= 1e-12)


def test_constant_feature_gets_zero_weight() -> None:
    x, y = make_data()
    x = np.column_stack([x, np.ones(len(y))])
    model = LassoRegression(alpha=0.1).fit(x, y)
    assert model.coef_[-1] == 0.0
    assert np.all(np.isfinite(model.coef_))
    assert model.coef_[0] > 1.0


def test_warns_when_not_converged() -> None:
    x, y = make_data()
    with pytest.warns(RuntimeWarning, match="did not converge"):
        LassoRegression(alpha=0.1, max_iter=1).fit(x, y)


@pytest.mark.parametrize("alpha", [0.0, -1.0])
def test_rejects_alpha_that_is_not_positive(alpha: float) -> None:
    with pytest.raises(ValueError, match="alpha"):
        LassoRegression(alpha=alpha)
