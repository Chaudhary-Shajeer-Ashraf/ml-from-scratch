"""Multilayer perceptron for classification, with gradients from backpropagation.

The derivation is in ``docs/derivations/backpropagation.md``.
"""

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from mlscratch._validation import Array
from mlscratch.classification import cross_entropy, sigmoid, softmax


def _activate(name: str, z: Array) -> Array:
    return np.maximum(z, 0.0) if name == "relu" else sigmoid(z)


def _slope(name: str, a: Array) -> Array:
    """Return the derivative of the activation, given its output a."""
    return (a > 0.0).astype(np.float64) if name == "relu" else a * (1.0 - a)


class MLP:
    """Fully connected network with softmax outputs.

    All weights and biases live in one vector, so any optimiser in
    ``mlscratch.optimisation`` can update the whole network in one step.

    Args:
        layer_sizes: Number of features, then units in each hidden layer, then classes.
        activation: ``"relu"`` or ``"sigmoid"``, used in every hidden layer.
        seed: Seed for the starting weights.

    Attributes:
        weights: Weight matrix of each layer, shape (inputs, outputs).
        biases: Bias vector of each layer, shape (outputs,).
    """

    def __init__(
        self, layer_sizes: Sequence[int], activation: str = "relu", seed: int = 0
    ) -> None:
        """Create the network with random starting weights and zero biases."""
        if len(layer_sizes) < 2 or min(layer_sizes) < 1:
            raise ValueError(
                f"layer_sizes needs at least two positive sizes, got {layer_sizes}"
            )
        if activation not in ("relu", "sigmoid"):
            raise ValueError(
                f"activation must be 'relu' or 'sigmoid', got {activation!r}"
            )
        self.layer_sizes = tuple(layer_sizes)
        self.activation = activation

        shapes = list(zip(self.layer_sizes[:-1], self.layer_sizes[1:], strict=True))
        self._parameters = np.zeros(sum(n * m + m for n, m in shapes))
        layers = self.split(self._parameters)
        self.weights = [weights for weights, _ in layers]
        self.biases = [biases for _, biases in layers]

        rng = np.random.default_rng(seed)
        for weights, (inputs, outputs) in zip(self.weights, shapes, strict=True):
            # He initialisation for ReLU and Glorot initialisation for sigmoid.
            variance = 2 / inputs if activation == "relu" else 2 / (inputs + outputs)
            weights[:] = rng.normal(scale=np.sqrt(variance), size=weights.shape)

    @property
    def parameters(self) -> Array:
        """A copy of all weights and biases as one vector. Assign to it to update."""
        return self._parameters.copy()

    @parameters.setter
    def parameters(self, values: Array) -> None:
        if values.shape != self._parameters.shape:
            raise ValueError(
                f"parameters must have shape {self._parameters.shape}, "
                f"got {values.shape}"
            )
        # Writing in place also updates the weights and biases, which are views.
        self._parameters[:] = values

    def split(self, vector: Array) -> list[tuple[Array, Array]]:
        """Return (weights, biases) per layer, as views of a parameter-sized vector."""
        layers = []
        position = 0
        for n, m in zip(self.layer_sizes[:-1], self.layer_sizes[1:], strict=True):
            end_of_weights = position + n * m
            weights = vector[position:end_of_weights].reshape(n, m)
            position = end_of_weights + m
            layers.append((weights, vector[end_of_weights:position]))
        return layers

    def scores(self, x: Array) -> Array:
        """Return the output scores before softmax, shape (n, classes)."""
        return self._forward(x)[1]

    def predict_proba(self, x: Array) -> Array:
        """Return class probabilities of shape (n, classes)."""
        return softmax(self.scores(x))

    def predict(self, x: Array) -> NDArray[np.int64]:
        """Return the number of the most probable class for each row."""
        return self.scores(x).argmax(axis=1)

    def loss_and_gradient(self, x: Array, targets: Array) -> tuple[float, Array]:
        """Return the mean cross-entropy and its gradient for all parameters.

        Args:
            x: Features of shape (n, d).
            targets: One-hot labels of shape (n, classes).
        """
        layer_inputs, scores = self._forward(x)
        if targets.shape != scores.shape:
            raise ValueError(
                f"targets must have shape {scores.shape}, got {targets.shape}"
            )

        gradient = np.empty_like(self._parameters)
        layer_gradients = self.split(gradient)
        # The derivative of the loss with respect to the scores of the current layer.
        delta = (softmax(scores) - targets) / len(x)
        for j in reversed(range(len(self.weights))):
            weight_gradient, bias_gradient = layer_gradients[j]
            weight_gradient[:] = layer_inputs[j].T @ delta
            bias_gradient[:] = delta.sum(axis=0)
            if j > 0:
                # The chain rule: back through the weights, then the activation.
                slope = _slope(self.activation, layer_inputs[j])
                delta = (delta @ self.weights[j].T) * slope
        return cross_entropy(scores, targets), gradient

    def _forward(self, x: Array) -> tuple[list[Array], Array]:
        """Return the input of every layer, and the output scores."""
        if x.ndim != 2 or x.shape[1] != self.layer_sizes[0]:
            raise ValueError(
                f"expected features of shape (n, {self.layer_sizes[0]}), got {x.shape}"
            )
        layer_inputs = [x]
        for weights, biases in zip(self.weights[:-1], self.biases[:-1], strict=True):
            z = layer_inputs[-1] @ weights + biases
            layer_inputs.append(_activate(self.activation, z))
        return layer_inputs, layer_inputs[-1] @ self.weights[-1] + self.biases[-1]
