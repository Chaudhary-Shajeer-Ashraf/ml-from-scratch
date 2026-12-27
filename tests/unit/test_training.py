"""Tests for mini-batch training of the multilayer perceptron."""

import numpy as np
import pytest
from numpy.typing import NDArray
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

from mlscratch.neural_networks import MLP, train
from mlscratch.optimisation import SGD, Adam

Array = NDArray[np.float64]


def make_data(n: int = 50) -> tuple[Array, Array]:
    """Return random points with 4 features, and one-hot labels for 3 classes."""
    rng = np.random.default_rng(0)
    return rng.normal(size=(n, 4)), np.eye(3)[rng.integers(3, size=n)]


def test_one_full_batch_epoch_is_one_optimiser_step() -> None:
    x, targets = make_data()
    network, reference = MLP([4, 6, 3]), MLP([4, 6, 3])
    loss, gradient = reference.loss_and_gradient(x, targets)
    rng = np.random.default_rng(0)
    history = train(network, x, targets, SGD(0.1), epochs=1, batch_size=50, rng=rng)
    expected = reference.parameters - 0.1 * gradient
    np.testing.assert_allclose(network.parameters, expected, atol=1e-14)
    assert history == pytest.approx([loss])


def test_reported_loss_is_the_mean_over_samples() -> None:
    # The steps are too small to matter, so every epoch must report the full loss. The
    # last batch has only 2 of the 50 samples and must count less.
    x, targets = make_data()
    network = MLP([4, 6, 3])
    loss = network.loss_and_gradient(x, targets)[0]
    rng = np.random.default_rng(0)
    history = train(network, x, targets, SGD(1e-12), epochs=2, batch_size=16, rng=rng)
    assert history == pytest.approx([loss, loss], rel=1e-9)


def test_takes_one_step_for_each_batch() -> None:
    x, targets = make_data()
    optimiser = SGD(0.1)
    rng = np.random.default_rng(0)
    train(MLP([4, 3]), x, targets, optimiser, epochs=3, batch_size=16, rng=rng)
    assert optimiser.steps_taken == 3 * 4


def test_calls_after_epoch_with_the_updated_network() -> None:
    x, targets = make_data()
    network = MLP([4, 3])
    seen = [network.parameters]
    train(
        network,
        x,
        targets,
        SGD(0.1),
        epochs=3,
        batch_size=16,
        rng=np.random.default_rng(0),
        after_epoch=lambda: seen.append(network.parameters),
    )
    assert len(seen) == 4
    assert all(not np.array_equal(a, b) for a, b in zip(seen, seen[1:], strict=False))
    np.testing.assert_array_equal(seen[-1], network.parameters)


def test_same_seed_gives_the_same_network() -> None:
    x, targets = make_data()
    results = []
    for seed in (1, 1, 2):
        network, rng = MLP([4, 6, 3]), np.random.default_rng(seed)
        train(network, x, targets, Adam(0.01), epochs=2, batch_size=16, rng=rng)
        results.append(network.parameters)
    np.testing.assert_array_equal(results[0], results[1])
    assert not np.array_equal(results[0], results[2])


def test_learns_to_recognise_digits() -> None:
    x, y = load_digits(return_X_y=True)
    x_train, x_test, y_train, y_test = train_test_split(
        x / 16.0, y, test_size=0.3, random_state=0, stratify=y
    )
    network, rng = MLP([64, 64, 10]), np.random.default_rng(0)
    history = train(
        network, x_train, np.eye(10)[y_train], Adam(0.003), 30, batch_size=32, rng=rng
    )
    assert history[-1] < 0.05 * history[0]
    assert np.mean(network.predict(x_test) == y_test) > 0.96


def test_rejects_invalid_input() -> None:
    x, targets = make_data()
    rng = np.random.default_rng(0)
    with pytest.raises(ValueError, match="epochs"):
        train(MLP([4, 3]), x, targets, SGD(0.1), epochs=0, batch_size=16, rng=rng)
    with pytest.raises(ValueError, match="rows"):
        train(MLP([4, 3]), x[:40], targets, SGD(0.1), epochs=1, batch_size=16, rng=rng)


@pytest.mark.parametrize("bad_value", [np.nan, np.inf])
@pytest.mark.parametrize("place", ["x", "targets"])
def test_rejects_values_that_are_not_finite(bad_value: float, place: str) -> None:
    x, targets = make_data()
    (x if place == "x" else targets)[0, 0] = bad_value
    network, rng = MLP([4, 3]), np.random.default_rng(0)
    before = network.parameters
    with pytest.raises(ValueError, match="NaN or infinite"):
        train(network, x, targets, SGD(0.1), epochs=1, batch_size=16, rng=rng)
    np.testing.assert_array_equal(network.parameters, before)


def test_rejects_empty_data() -> None:
    x, targets = make_data()
    rng = np.random.default_rng(0)
    with pytest.raises(ValueError, match="empty"):
        train(MLP([4, 3]), x[:0], targets[:0], SGD(0.1), 1, batch_size=16, rng=rng)
