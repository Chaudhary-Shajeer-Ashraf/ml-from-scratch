"""Tests for the optimisers, learning-rate schedules and mini-batches."""

from collections.abc import Callable

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from numpy.typing import NDArray
from sklearn.neural_network._stochastic_optimizers import AdamOptimizer, SGDOptimizer

from mlscratch.optimisation import (
    SGD,
    Adam,
    Momentum,
    Optimiser,
    RMSProp,
    cosine_decay,
    minibatches,
    optimise,
    step_decay,
)

Array = NDArray[np.float64]

START = np.array([1.0, -2.0])
GRADIENT = np.array([4.0, -0.5])
CURVATURE = np.array([1.0, 100.0])


def quadratic_gradient(w: Array) -> Array:
    """Return the gradient of a narrow valley with its minimum at zero."""
    return CURVATURE * w


def rosenbrock_gradient(w: Array) -> Array:
    """Return the gradient of a non-convex function with its minimum at (1, 1)."""
    a, b = w
    return np.array([-2 * (1 - a) - 400 * a * (b - a**2), 200 * (b - a**2)])


def test_sgd_step() -> None:
    np.testing.assert_allclose(SGD(0.1).step(START, GRADIENT), [0.6, -1.95])


def test_momentum_remembers_earlier_gradients() -> None:
    optimiser = Momentum(0.1, beta=0.5)
    first = optimiser.step(START, GRADIENT)
    second = optimiser.step(first, GRADIENT)
    np.testing.assert_allclose(START - first, 0.1 * GRADIENT)
    # The velocity is now 0.5 * g + g.
    np.testing.assert_allclose(first - second, 0.1 * 1.5 * GRADIENT)


def test_rmsprop_first_step() -> None:
    # The average of g^2 is 0.1 * g^2, so the step is 0.01 * sign(g) / sqrt(0.1).
    moved = START - RMSProp(0.01, beta=0.9).step(START, GRADIENT)
    np.testing.assert_allclose(moved, 0.01 * np.sign(GRADIENT) / np.sqrt(0.1))


def test_rmsprop_remembers_earlier_gradients() -> None:
    optimiser = RMSProp(0.01, beta=0.9)
    first = optimiser.step(START, GRADIENT)
    second = optimiser.step(first, 2 * GRADIENT)
    # The average of g^2 is now 0.9 * 0.1 * g^2 + 0.1 * (2g)^2 = 0.49 * g^2.
    np.testing.assert_allclose(first - second, 0.01 * 2 * np.sign(GRADIENT) / 0.7)


@given(scale=st.floats(1e-3, 1e3))
def test_adam_first_step_does_not_depend_on_gradient_size(scale: float) -> None:
    moved = START - Adam(0.01).step(START, scale * GRADIENT)
    np.testing.assert_allclose(moved, 0.01 * np.sign(GRADIENT), rtol=1e-4)


@pytest.mark.parametrize(
    ("ours", "make_reference"),
    [
        (
            Adam(0.01),
            lambda w: AdamOptimizer([w], learning_rate_init=0.01, epsilon=1e-12),
        ),
        (
            Momentum(0.001, beta=0.9),
            lambda w: SGDOptimizer(
                [w], learning_rate_init=0.001, momentum=0.9, nesterov=False
            ),
        ),
    ],
    ids=["adam", "momentum"],
)
def test_path_matches_scikit_learn(
    ours: Optimiser, make_reference: Callable[[Array], AdamOptimizer]
) -> None:
    reference_w = START.copy()
    reference = make_reference(reference_w)
    for _ in range(100):
        reference.update_params([reference_w], [quadratic_gradient(reference_w)])
    w = optimise(quadratic_gradient, START, ours, steps=100)[-1]
    np.testing.assert_allclose(w, reference_w, atol=1e-6)


@pytest.mark.parametrize(
    "optimiser",
    [
        SGD(0.01),
        Momentum(0.01),
        RMSProp(step_decay(0.1, factor=0.5, every=100)),
        Adam(0.1),
    ],
    ids=["sgd", "momentum", "rmsprop", "adam"],
)
def test_reaches_the_minimum_of_a_quadratic(optimiser: Optimiser) -> None:
    w = optimise(quadratic_gradient, START, optimiser, steps=2000)[-1]
    np.testing.assert_allclose(w, 0.0, atol=1e-4)


def test_adam_reaches_the_minimum_of_a_non_convex_function() -> None:
    start = np.array([-1.5, 2.0])
    w = optimise(rosenbrock_gradient, start, Adam(0.02), steps=10_000)[-1]
    np.testing.assert_allclose(w, [1.0, 1.0], atol=1e-3)


def test_momentum_beats_plain_descent_in_a_narrow_valley() -> None:
    plain = optimise(quadratic_gradient, START, SGD(0.01), steps=200)[-1]
    momentum = optimise(quadratic_gradient, START, Momentum(0.01), steps=200)[-1]
    assert np.linalg.norm(momentum) < np.linalg.norm(plain) / 10


def test_optimise_returns_the_whole_path() -> None:
    path = optimise(quadratic_gradient, START, SGD(0.001), steps=5)
    assert path.shape == (6, 2)
    np.testing.assert_array_equal(path[0], START)


def test_steps_do_not_change_the_input_weights() -> None:
    w = START.copy()
    for optimiser in (SGD(0.1), Momentum(0.1), RMSProp(0.1), Adam(0.1)):
        optimiser.step(w, GRADIENT)
    np.testing.assert_array_equal(w, START)


def test_step_decay() -> None:
    schedule = step_decay(1.0, factor=0.5, every=10)
    assert [schedule(t) for t in (0, 9, 10, 25)] == [1.0, 1.0, 0.5, 0.25]


def test_cosine_decay() -> None:
    schedule = cosine_decay(2.0, total_steps=100)
    values = [schedule(t) for t in (0, 50, 100, 150)]
    np.testing.assert_allclose(values, [2.0, 1.0, 0.0, 0.0], atol=1e-12)


def test_optimiser_follows_the_schedule() -> None:
    optimiser = SGD(step_decay(1.0, factor=0.1, every=1))
    path = optimise(lambda w: np.ones(1), np.zeros(1), optimiser, steps=3)
    np.testing.assert_allclose(path[:, 0], [0.0, -1.0, -1.1, -1.11])


@given(n=st.integers(1, 50), batch_size=st.integers(1, 60))
def test_minibatches_use_every_row_once(n: int, batch_size: int) -> None:
    batches = list(minibatches(n, batch_size, np.random.default_rng(0)))
    assert all(len(batch) <= batch_size for batch in batches)
    np.testing.assert_array_equal(np.sort(np.concatenate(batches)), np.arange(n))


def test_minibatches_are_shuffled_differently_in_each_pass() -> None:
    rng = np.random.default_rng(0)
    first, second = (np.concatenate(list(minibatches(100, 10, rng))) for _ in "12")
    assert not np.array_equal(first, np.arange(100))
    assert not np.array_equal(first, second)


def test_minibatch_gradients_average_to_the_full_gradient() -> None:
    rng = np.random.default_rng(0)
    x, y, w = rng.normal(size=(100, 3)), rng.normal(size=100), rng.normal(size=3)

    def gradient(rows: NDArray[np.int64]) -> Array:
        return x[rows].T @ (x[rows] @ w - y[rows]) / len(rows)

    average = np.mean([gradient(rows) for rows in minibatches(100, 20, rng)], axis=0)
    np.testing.assert_allclose(average, gradient(np.arange(100)))


def test_rejects_invalid_settings() -> None:
    with pytest.raises(ValueError, match="learning_rate"):
        SGD(0.0)
    with pytest.raises(ValueError, match="beta"):
        Momentum(0.1, beta=1.0)
    with pytest.raises(ValueError, match="beta"):
        RMSProp(0.1, beta=-0.1)
    with pytest.raises(ValueError, match="beta"):
        Adam(0.1, beta2=1.0)
    with pytest.raises(ValueError, match="batch_size"):
        next(minibatches(10, 0, np.random.default_rng(0)))


def test_schedules_reject_invalid_settings() -> None:
    with pytest.raises(ValueError, match="initial"):
        step_decay(0.0, factor=0.5, every=10)
    with pytest.raises(ValueError, match="factor"):
        step_decay(1.0, factor=1.5, every=10)
    with pytest.raises(ValueError, match="every"):
        step_decay(1.0, factor=0.5, every=0)
    with pytest.raises(ValueError, match="initial"):
        cosine_decay(-1.0, total_steps=10)
    with pytest.raises(ValueError, match="total_steps"):
        cosine_decay(1.0, total_steps=0)
