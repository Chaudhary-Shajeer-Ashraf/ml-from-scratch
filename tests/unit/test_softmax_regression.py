"""Tests for softmax regression against known answers and scikit-learn."""

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from numpy.typing import NDArray
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression as SklearnLogisticRegression
from sklearn.model_selection import train_test_split

from mlscratch.classification import (
    LogisticRegression,
    SoftmaxRegression,
    cross_entropy,
    cross_entropy_gradient,
    softmax,
)

Array = NDArray[np.float64]


def make_data(seed: int = 0, n: int = 150) -> tuple[Array, Array]:
    """Return three overlapping groups of points with labels 0, 1 and 2."""
    rng = np.random.default_rng(seed)
    y = np.arange(n) % 3
    centres = np.array([[1.0, 0.0], [-1.0, 1.0], [0.0, -1.0]])
    return centres[y] + rng.normal(size=(n, 2)), y.astype(np.float64)


def test_softmax_known_values() -> None:
    z = np.log(np.array([[1.0, 2.0, 5.0]]))
    np.testing.assert_allclose(softmax(z), [[0.125, 0.25, 0.625]])


@pytest.mark.filterwarnings("error")
def test_softmax_is_stable_for_extreme_values() -> None:
    np.testing.assert_allclose(softmax(np.array([[1000.0, 0.0]])), [[1.0, 0.0]])


@settings(deadline=None, max_examples=50)
@given(seed=st.integers(0, 10_000), shift=st.floats(-100.0, 100.0))
def test_softmax_ignores_a_shift_of_all_scores(seed: int, shift: float) -> None:
    z = np.random.default_rng(seed).normal(size=(4, 3))
    np.testing.assert_allclose(softmax(z + shift), softmax(z), atol=1e-10)
    np.testing.assert_allclose(softmax(z).sum(axis=1), 1.0)


def test_loss_is_log_of_class_count_when_all_scores_are_zero() -> None:
    assert cross_entropy(np.zeros((2, 5)), np.eye(5)[[0, 3]]) == pytest.approx(
        np.log(5.0)
    )


@pytest.mark.filterwarnings("error")
def test_loss_is_finite_for_confident_wrong_predictions() -> None:
    loss = cross_entropy(np.array([[1000.0, 0.0]]), np.array([[0.0, 1.0]]))
    assert loss == pytest.approx(1000.0)


def test_gradient_matches_finite_differences() -> None:
    x, y = make_data()
    targets = np.eye(3)[y.astype(int)]
    w = np.random.default_rng(1).normal(size=(2, 3))
    step = 1e-5
    numeric = np.zeros_like(w)
    for index in np.ndindex(*w.shape):
        change = np.zeros_like(w)
        change[index] = step
        numeric[index] = (
            cross_entropy(x @ (w + change), targets)
            - cross_entropy(x @ (w - change), targets)
        ) / (2 * step)
    analytic = cross_entropy_gradient(x, targets, w)
    error = np.linalg.norm(analytic - numeric) / np.linalg.norm(analytic + numeric)
    assert error < 1e-6


@pytest.mark.parametrize("alpha", [0.001, 0.1])
def test_weights_match_scikit_learn(alpha: float) -> None:
    x, y = make_data()
    model = SoftmaxRegression(alpha=alpha).fit(x, y)
    reference = SklearnLogisticRegression(
        alpha=alpha * len(y), tol=1e-10, max_iter=10_000
    ).fit(x, y)
    np.testing.assert_allclose(model.coef_, reference.coef_, atol=1e-5)
    np.testing.assert_allclose(
        model.predict_proba(x), reference.predict_proba(x), atol=1e-5
    )


def test_two_classes_give_the_same_result_as_logistic_regression() -> None:
    x, y = make_data()
    x, y = x[y < 2], y[y < 2]
    # Softmax splits the weight between two classes, which halves the penalty.
    both = SoftmaxRegression(alpha=0.1).fit(x, y).predict_proba(x)
    single = LogisticRegression(alpha=0.05).fit(x, y).predict_proba(x)
    np.testing.assert_allclose(both[:, 1], single, atol=1e-5)


def test_digits_accuracy_is_within_one_percent_of_scikit_learn() -> None:
    x, y = load_digits(return_X_y=True)
    x_train, x_test, y_train, y_test = train_test_split(
        x / 16.0, y.astype(np.float64), test_size=0.3, random_state=0, stratify=y
    )
    model = SoftmaxRegression(alpha=0.001, tol=1e-4).fit(x_train, y_train)
    reference = SklearnLogisticRegression(
        alpha=0.001 * len(y_train), max_iter=10_000
    ).fit(x_train, y_train)
    accuracy = np.mean(model.predict(x_test) == y_test)
    assert accuracy > 0.9
    assert abs(accuracy - reference.score(x_test, y_test)) <= 0.01


@settings(deadline=None, max_examples=25)
@given(seed=st.integers(0, 10_000))
def test_objective_never_increases(seed: int) -> None:
    x, y = make_data(seed)
    objective = np.array(SoftmaxRegression(alpha=0.1).fit(x, y).loss_history_)
    assert len(objective) > 1
    assert np.all(np.diff(objective) <= 1e-12)


def test_recorded_objective_includes_the_penalty() -> None:
    x, y = make_data()
    model = SoftmaxRegression(alpha=0.1).fit(x, y)
    scores = x @ model.coef_.T + model.intercept_
    loss = cross_entropy(scores, np.eye(3)[y.astype(int)])
    penalty = 0.1 / 2 * np.sum(model.coef_**2)
    assert model.loss_history_[-1] == pytest.approx(loss + penalty)


def test_predicts_the_original_labels() -> None:
    x = np.array([[-5.0], [0.0], [5.0]])
    y = np.array([10.0, 20.0, 40.0])
    model = SoftmaxRegression(alpha=0.1).fit(x, y)
    np.testing.assert_array_equal(model.classes_, y)
    np.testing.assert_array_equal(model.predict(x), y)


def test_warns_when_not_converged() -> None:
    x, y = make_data()
    with pytest.warns(RuntimeWarning, match="did not converge"):
        SoftmaxRegression(max_iter=1).fit(x, y)


def test_rejects_a_single_class() -> None:
    with pytest.raises(ValueError, match="two classes"):
        SoftmaxRegression().fit(np.ones((2, 1)), np.ones(2))


def test_rejects_mismatched_shapes() -> None:
    with pytest.raises(ValueError, match="shape"):
        SoftmaxRegression().fit(np.ones((3, 1)), np.array([0.0, 1.0]))


def test_rejects_negative_alpha() -> None:
    with pytest.raises(ValueError, match="alpha"):
        SoftmaxRegression(alpha=-1.0)


def test_predict_requires_fit() -> None:
    with pytest.raises(RuntimeError, match="fit"):
        SoftmaxRegression().predict(np.ones((1, 1)))


def test_shifting_the_features_does_not_slow_training() -> None:
    x, y = make_data()
    base = SoftmaxRegression(alpha=0.1).fit(x, y)
    shifted = SoftmaxRegression(alpha=0.1).fit(x + 100.0, y)
    assert len(shifted.loss_history_) <= len(base.loss_history_) + 1
    np.testing.assert_allclose(shifted.coef_, base.coef_, atol=1e-6)
