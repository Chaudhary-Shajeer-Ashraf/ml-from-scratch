"""Tests for the multilayer perceptron and gradient checking."""

import numpy as np
import pytest
from numpy.typing import NDArray
from sklearn.neural_network import MLPClassifier

from mlscratch.classification import cross_entropy, cross_entropy_gradient, softmax
from mlscratch.neural_networks import MLP, numerical_gradient, relative_error
from mlscratch.optimisation import Adam

Array = NDArray[np.float64]

both_activations = pytest.mark.parametrize("activation", ["relu", "sigmoid"])


def make_data(seed: int = 0, n: int = 20) -> tuple[Array, Array]:
    """Return random points with 4 features, and one-hot labels for 3 classes."""
    rng = np.random.default_rng(seed)
    return rng.normal(size=(n, 4)), np.eye(3)[rng.integers(3, size=n)]


def loss_at(network: MLP, parameters: Array, x: Array, targets: Array) -> float:
    """Return the loss for the given parameters, and leave the network unchanged."""
    original = network.parameters
    network.parameters = parameters
    loss = network.loss_and_gradient(x, targets)[0]
    network.parameters = original
    return loss


def test_numerical_gradient_of_a_known_function() -> None:
    w = np.array([[1.0, -2.0], [0.5, 3.0]])
    gradient = numerical_gradient(lambda w: float(np.sum(w**3)), w)
    np.testing.assert_allclose(gradient, 3 * w**2, rtol=1e-8)


def test_relative_error() -> None:
    assert relative_error(np.array([3.0, 4.0]), np.array([3.0, 4.0])) == 0.0
    assert relative_error(np.zeros(2), np.zeros(2)) == 0.0
    # The difference has length 5, and the lengths add up to 5 + 10.
    assert relative_error(np.array([3.0, 4.0]), np.array([6.0, 8.0])) == pytest.approx(
        1 / 3
    )
    # A gradient with the wrong sign has the largest possible error.
    assert relative_error(np.array([1.0]), np.array([-1.0])) == 1.0


def test_relative_error_rejects_different_shapes() -> None:
    # NumPy would broadcast these two and report a perfect match.
    with pytest.raises(ValueError, match="shape"):
        relative_error(np.ones((3, 1)), np.ones(3))


def test_forward_matches_hand_calculation() -> None:
    network = MLP([2, 2, 2], activation="relu")
    network.weights[0][:] = [[1.0, -1.0], [2.0, 1.0]]
    network.biases[0][:] = [0.5, -4.0]
    network.weights[1][:] = [[1.0, 0.0], [5.0, 5.0]]
    network.biases[1][:] = [0.0, 1.0]
    # The hidden scores are (1 + 2 + 0.5, -1 + 1 - 4) = (3.5, -4), and ReLU gives
    # (3.5, 0).
    np.testing.assert_allclose(network.scores(np.array([[1.0, 1.0]])), [[3.5, 1.0]])


@both_activations
@pytest.mark.parametrize("sizes", [[4, 3], [4, 6, 3], [4, 7, 5, 3]])
@pytest.mark.parametrize("seed", range(3))
def test_backpropagation_matches_numerical_gradient(
    activation: str, sizes: list[int], seed: int
) -> None:
    x, targets = make_data(seed)
    network = MLP(sizes, activation=activation, seed=seed)
    analytic = network.loss_and_gradient(x, targets)[1]
    numeric = numerical_gradient(
        lambda p: loss_at(network, p, x, targets), network.parameters
    )
    assert relative_error(analytic, numeric) < 1e-6


@both_activations
def test_every_layer_passes_the_gradient_check(activation: str) -> None:
    # One error for all parameters could hide a mistake in a layer with small gradients.
    x, targets = make_data()
    network = MLP([4, 7, 5, 3], activation=activation)
    analytic = network.loss_and_gradient(x, targets)[1]
    numeric = numerical_gradient(
        lambda p: loss_at(network, p, x, targets), network.parameters
    )
    parts = zip(network.split(analytic), network.split(numeric), strict=True)
    for (weights, biases), (numeric_weights, numeric_biases) in parts:
        assert relative_error(weights, numeric_weights) < 1e-6
        assert relative_error(biases, numeric_biases) < 1e-6


def test_no_hidden_layer_gives_softmax_regression() -> None:
    x, targets = make_data()
    network = MLP([4, 3])
    design = np.column_stack([x, np.ones(len(x))])
    w = np.vstack([network.weights[0], network.biases[0]])
    loss, gradient = network.loss_and_gradient(x, targets)
    assert loss == pytest.approx(cross_entropy(design @ w, targets))
    expected = cross_entropy_gradient(design, targets, w)
    np.testing.assert_allclose(gradient.reshape(5, 3), expected)
    np.testing.assert_allclose(network.predict_proba(x), softmax(design @ w))


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize(
    ("ours", "theirs"), [("relu", "relu"), ("sigmoid", "logistic")]
)
def test_matches_scikit_learn(ours: str, theirs: str) -> None:
    x, targets = make_data(n=30)
    labels = targets.argmax(axis=1)
    network = MLP([4, 6, 5, 3], activation=ours)
    # One full-batch step of plain descent with rate 1 changes the weights by minus the
    # gradient, so the change shows the gradient of scikit-learn.
    reference = MLPClassifier(
        (6, 5),
        activation=theirs,
        solver="sgd",
        alpha=0.0,
        batch_size=30,
        learning_rate_init=1.0,
        momentum=0.0,
    ).partial_fit(x, labels, classes=[0, 1, 2])
    for j in range(3):
        reference.coefs_[j][:] = network.weights[j]
        reference.intercepts_[j][:] = network.biases[j]
    np.testing.assert_allclose(network.predict_proba(x), reference.predict_proba(x))

    reference.partial_fit(x, labels)
    gradients = network.split(network.loss_and_gradient(x, targets)[1])
    for j, (weights, biases) in enumerate(gradients):
        np.testing.assert_allclose(
            network.weights[j] - reference.coefs_[j], weights, atol=1e-12
        )
        np.testing.assert_allclose(
            network.biases[j] - reference.intercepts_[j], biases, atol=1e-12
        )


def test_parameters_are_one_vector_that_updates_every_layer() -> None:
    network = MLP([4, 6, 3])
    assert network.parameters.shape == (4 * 6 + 6 + 6 * 3 + 3,)
    network.parameters = np.arange(51.0)
    np.testing.assert_array_equal(network.weights[0], np.arange(24.0).reshape(4, 6))
    np.testing.assert_array_equal(network.biases[0], np.arange(24.0, 30.0))
    np.testing.assert_array_equal(network.biases[1], [48.0, 49.0, 50.0])
    network.parameters[0] = 99.0  # Changes a copy, not the network.
    assert network.weights[0][0, 0] == 0.0


@pytest.mark.parametrize(
    ("activation", "variance"), [("relu", 2 / 400), ("sigmoid", 2 / (400 + 300))]
)
def test_starting_weights_have_the_right_size(activation: str, variance: float) -> None:
    network = MLP([400, 300, 10], activation=activation)
    assert network.weights[0].mean() == pytest.approx(0.0, abs=1e-3)
    assert network.weights[0].var() == pytest.approx(variance, rel=0.02)
    np.testing.assert_array_equal(network.biases[0], 0.0)


def test_same_seed_gives_the_same_start() -> None:
    first, second, other = (MLP([4, 6, 3], seed=s).parameters for s in (1, 1, 2))
    np.testing.assert_array_equal(first, second)
    assert not np.array_equal(first, other)


@both_activations
def test_learns_xor_which_no_linear_model_can(activation: str) -> None:
    x = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
    labels = np.array([0, 1, 1, 0])
    network, optimiser = MLP([2, 8, 2], activation=activation), Adam(0.05)
    for _ in range(500):
        gradient = network.loss_and_gradient(x, np.eye(2)[labels])[1]
        network.parameters = optimiser.step(network.parameters, gradient)
    np.testing.assert_array_equal(network.predict(x), labels)
    assert network.loss_and_gradient(x, np.eye(2)[labels])[0] < 0.05


@pytest.mark.parametrize("sizes", [[4], [4, 0, 3]])
def test_rejects_invalid_layer_sizes(sizes: list[int]) -> None:
    with pytest.raises(ValueError, match="layer_sizes"):
        MLP(sizes)


def test_rejects_unknown_activation() -> None:
    with pytest.raises(ValueError, match="activation"):
        MLP([4, 3], activation="magic")


def test_rejects_wrong_shapes() -> None:
    x, targets = make_data()
    network = MLP([4, 3])
    with pytest.raises(ValueError, match="features"):
        network.scores(x[:, :2])
    with pytest.raises(ValueError, match="targets"):
        network.loss_and_gradient(x, targets[:1])
    with pytest.raises(ValueError, match="parameters"):
        network.parameters = np.zeros(1)
