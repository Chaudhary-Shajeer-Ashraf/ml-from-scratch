"""Gradient checking: compare a gradient with one computed from the loss alone."""

from collections.abc import Callable

import numpy as np

from mlscratch._validation import Array


def numerical_gradient(
    function: Callable[[Array], float], w: Array, step: float = 1e-5
) -> Array:
    """Return the gradient of function at w from central differences.

    Each entry is ``(f(w + step) - f(w - step)) / (2 * step)`` with only that entry of w
    changed. This needs two calls per entry, so it is for tests, not for training.
    """
    gradient = np.empty(w.shape)
    for index in np.ndindex(w.shape):
        change = np.zeros(w.shape)
        change[index] = step
        gradient[index] = (function(w + change) - function(w - change)) / (2 * step)
    return gradient


def relative_error(first: Array, second: Array) -> float:
    """Return ``||a - b|| / (||a|| + ||b||)``: 0 for equal and 1 for opposite arrays."""
    if first.shape != second.shape:
        raise ValueError(f"shapes must be equal, got {first.shape} and {second.shape}")
    total = float(np.linalg.norm(first) + np.linalg.norm(second))
    if total == 0.0:
        return 0.0
    return float(np.linalg.norm(first - second)) / total
