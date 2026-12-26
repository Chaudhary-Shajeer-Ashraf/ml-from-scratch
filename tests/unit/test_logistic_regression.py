"""Tests for logistic regression against known answers and scikit-learn."""

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from numpy.typing import NDArray
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression as SklearnLogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from mlscratch.classification import (
    LogisticRegression,
    log_loss,
    log_loss_gradient,
    sigmoid,
)

Array = NDArray[np.float64]


def make_data(seed: int = 0, n: int = 200) -> tuple[Array, Array]:
    """Return noisy binary labels that depend on the first two of three features."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 3))
    probability = 1.0 / (1.0 + np.exp(-(2.0 * x[:, 0] - x[:, 1] + 0.5)))
    return x, (rng.random(n) < probability).astype(np.float64)


def scikit_learn_model(alpha: float, n: int) -> SklearnLogisticRegression:
    """Return the scikit-learn model with the same objective as ours."""
    return SklearnLogisticRegression(alpha=n * alpha, tol=1e-10, max_iter=10_000)


def test_sigmoid_known_values() -> None:
    np.testing.assert_allclose(sigmoid(np.array([0.0, np.log(3.0)])), [0.5, 0.75])


@pytest.mark.filterwarnings("error")
def test_sigmoid_is_stable_for_extreme_values() -> None:
    np.testing.assert_allclose(sigmoid(np.array([-1000.0, 1000.0])), [0.0, 1.0])


def test_loss_is_log_two_when_all_scores_are_zero() -> None:
    assert log_loss(np.zeros(4), np.array([0.0, 1.0, 1.0, 0.0])) == pytest.approx(
        np.log(2.0)
    )


@pytest.mark.filterwarnings("error")
def test_loss_is_finite_for_confident_wrong_predictions() -> None:
    # The loss of a wrong prediction grows like the size of the score.
    loss = log_loss(np.array([1000.0, -1000.0]), np.array([0.0, 1.0]))
    assert loss == pytest.approx(1000.0)


def test_gradient_matches_finite_differences() -> None:
    x, y = make_data()
    w = np.array([0.5, -1.0, 2.0])
    step = 1e-5
    numeric = np.array(
        [
            (log_loss(x @ (w + step * e), y) - log_loss(x @ (w - step * e), y))
            / (2 * step)
            for e in np.eye(3)
        ]
    )
    analytic = log_loss_gradient(x, y, w)
    error = np.linalg.norm(analytic - numeric) / np.linalg.norm(analytic + numeric)
    assert error < 1e-6


@pytest.mark.parametrize("alpha", [0.001, 0.1])
def test_weights_match_scikit_learn(alpha: float) -> None:
    x, y = make_data()
    model = LogisticRegression(alpha=alpha).fit(x, y)
    reference = scikit_learn_model(alpha, len(y)).fit(x, y)
    np.testing.assert_allclose(model.coef_, reference.coef_[0], atol=1e-5)
    assert model.intercept_ == pytest.approx(reference.intercept_[0], abs=1e-5)
    np.testing.assert_allclose(
        model.predict_proba(x), reference.predict_proba(x)[:, 1], atol=1e-5
    )


def test_accuracy_is_within_one_percent_of_scikit_learn() -> None:
    x, y = load_breast_cancer(return_X_y=True)
    x_train, x_test, y_train, y_test = train_test_split(
        x, y.astype(np.float64), test_size=0.3, random_state=0, stratify=y
    )
    scaler = StandardScaler().fit(x_train)
    x_train, x_test = scaler.transform(x_train), scaler.transform(x_test)
    ours = LogisticRegression(alpha=0.01).fit(x_train, y_train).predict(x_test)
    reference = scikit_learn_model(0.01, len(y_train)).fit(x_train, y_train)
    ours_accuracy = np.mean(ours == y_test)
    assert ours_accuracy > 0.9
    assert abs(ours_accuracy - reference.score(x_test, y_test)) <= 0.01


@settings(deadline=None, max_examples=25)
@given(seed=st.integers(0, 10_000))
def test_objective_never_increases(seed: int) -> None:
    x, y = make_data(seed)
    objective = np.array(LogisticRegression(alpha=0.1).fit(x, y).loss_history_)
    assert len(objective) > 1
    assert np.all(np.diff(objective) <= 1e-12)


def test_warns_on_separable_data_without_a_penalty() -> None:
    # The weights grow forever, because larger ones always lower the loss.
    x = np.array([[-1.0], [1.0]])
    with pytest.warns(RuntimeWarning, match="did not converge"):
        LogisticRegression(alpha=0.0, max_iter=100).fit(x, np.array([0.0, 1.0]))


@pytest.mark.parametrize("labels", [[0.0, 2.0], [-1.0, 1.0], [1.0, 1.0]])
def test_rejects_labels_that_are_not_zero_and_one(labels: list[float]) -> None:
    with pytest.raises(ValueError, match="labels"):
        LogisticRegression().fit(np.ones((2, 1)), np.array(labels))


def test_rejects_mismatched_shapes() -> None:
    with pytest.raises(ValueError, match="shape"):
        LogisticRegression().fit(np.ones((3, 1)), np.array([0.0, 1.0]))


def test_rejects_negative_alpha() -> None:
    with pytest.raises(ValueError, match="alpha"):
        LogisticRegression(alpha=-1.0)


def test_predict_requires_fit() -> None:
    with pytest.raises(RuntimeError, match="fit"):
        LogisticRegression().predict(np.ones((1, 1)))


def test_shifting_the_features_does_not_slow_training() -> None:
    x, y = make_data()
    base = LogisticRegression(alpha=0.1).fit(x, y)
    shifted = LogisticRegression(alpha=0.1).fit(x + 100.0, y)
    assert len(shifted.loss_history_) <= len(base.loss_history_) + 1
    np.testing.assert_allclose(shifted.coef_, base.coef_, atol=1e-6)
