"""Check backpropagation, show vanishing gradients, and solve a non-linear problem."""

import numpy as np

from mlscratch.classification import SoftmaxRegression
from mlscratch.neural_networks import MLP, numerical_gradient, relative_error
from mlscratch.optimisation import Adam


def make_xor(n: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Return four noisy groups, where opposite corners share a class."""
    corners = rng.integers(2, size=(n, 2))
    x = 2.0 * corners - 1.0 + rng.normal(scale=0.35, size=(n, 2))
    return x, corners[:, 0] ^ corners[:, 1]


def check_gradients() -> None:
    """Compare backpropagation with numerical gradients for several step sizes."""
    rng = np.random.default_rng(0)
    x, targets = rng.normal(size=(20, 4)), np.eye(3)[rng.integers(3, size=20)]
    print("Relative error between backpropagation and numerical gradients")
    print(f"{'Step size':>10}{'ReLU':>11}{'Sigmoid':>11}")
    for step in (1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-8, 1e-10, 1e-12):
        print(f"{step:10.0e}", end="")
        for activation in ("relu", "sigmoid"):
            network = MLP([4, 7, 5, 3], activation=activation)
            exact = network.loss_and_gradient(x, targets)[1]

            def loss(parameters: np.ndarray, network: MLP = network) -> float:
                network.parameters = parameters
                return network.loss_and_gradient(x, targets)[0]

            numeric = numerical_gradient(loss, network.parameters, step)
            print(f"{relative_error(exact, numeric):11.1e}", end="")
        print()


def show_vanishing_gradients() -> None:
    """Print the size of the gradient in each layer of a deep network."""
    rng = np.random.default_rng(0)
    x, targets = rng.normal(size=(200, 20)), np.eye(5)[rng.integers(5, size=200)]
    sizes = [20] + [50] * 8 + [5]
    print("\nLength of the weight gradient in each layer, before training")
    print(f"{'Layer':>10}{'ReLU':>11}{'Sigmoid':>11}")
    lengths = []
    for activation in ("relu", "sigmoid"):
        network = MLP(sizes, activation=activation)
        gradient = network.loss_and_gradient(x, targets)[1]
        lengths.append([np.linalg.norm(w) for w, _ in network.split(gradient)])
    for layer, (relu, sigmoid) in enumerate(zip(*lengths, strict=True), start=1):
        print(f"{layer:10}{relu:11.1e}{sigmoid:11.1e}")


def solve_xor() -> None:
    """Compare a linear model with a network that has one hidden layer."""
    rng = np.random.default_rng(0)
    x_train, y_train = make_xor(400, rng)
    x_test, y_test = make_xor(400, rng)
    linear = SoftmaxRegression().fit(x_train, y_train.astype(np.float64))
    print("\nNoisy XOR: accuracy on 400 test points")
    print(f"  Most common class:  {np.bincount(y_test).max() / len(y_test):.1%}")
    print(f"  Softmax regression: {np.mean(linear.predict(x_test) == y_test):.1%}")
    for activation in ("relu", "sigmoid"):
        network, optimiser = MLP([2, 16, 2], activation=activation), Adam(0.01)
        for _ in range(1000):
            gradient = network.loss_and_gradient(x_train, np.eye(2)[y_train])[1]
            network.parameters = optimiser.step(network.parameters, gradient)
        accuracy = np.mean(network.predict(x_test) == y_test)
        print(f"  Network, {activation + ':':10} {accuracy:.1%}")


if __name__ == "__main__":
    check_gradients()
    show_vanishing_gradients()
    solve_xor()
