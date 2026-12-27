"""Mini-batch training for the multilayer perceptron."""

from collections.abc import Callable

import numpy as np

from mlscratch._validation import Array, check_features
from mlscratch.neural_networks.mlp import MLP
from mlscratch.optimisation import Optimiser, minibatches


def train(
    network: MLP,
    x: Array,
    targets: Array,
    optimiser: Optimiser,
    epochs: int,
    batch_size: int,
    rng: np.random.Generator,
    after_epoch: Callable[[], None] | None = None,
) -> list[float]:
    """Train the network in place.

    Args:
        network: The network to train.
        x: Features of shape (n, d).
        targets: One-hot labels of shape (n, classes).
        optimiser: A new optimiser from ``mlscratch.optimisation``.
        epochs: Number of passes over the data.
        batch_size: Number of samples per step.
        rng: Random generator that shuffles the data before each pass.
        after_epoch: Called after each pass, for example to measure validation accuracy.

    Returns:
        The mean loss of each epoch. Every sample is measured just before the step that
        uses it, so the loss is that of a network that is still changing.
    """
    if epochs < 1:
        raise ValueError(f"epochs must be at least 1, got {epochs}")
    if len(x) != len(targets):
        raise ValueError(f"x has {len(x)} rows, but targets has {len(targets)}")
    check_features(x)
    if not np.isfinite(targets).all():
        raise ValueError("targets contain NaN or infinite values")
    history = []
    for _ in range(epochs):
        total = 0.0
        for rows in minibatches(len(x), batch_size, rng):
            loss, gradient = network.loss_and_gradient(x[rows], targets[rows])
            network.parameters = optimiser.step(network.parameters, gradient)
            total += loss * len(rows)
        history.append(total / len(x))
        if after_epoch is not None:
            after_epoch()
    return history
