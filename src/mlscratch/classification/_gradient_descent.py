"""Training loop shared by the classification models."""

import warnings
from collections.abc import Callable

import numpy as np

from mlscratch._validation import Array


def minimise(
    objective: Callable[[Array], float],
    gradient: Callable[[Array], Array],
    start: Array,
    step: float,
    max_iter: int,
    tol: float,
) -> tuple[Array, list[float]]:
    """Run gradient descent until the gradient norm falls below tol.

    Returns:
        The final weights, and the objective before each step.
    """
    w = start
    history = []
    for _ in range(max_iter):
        history.append(objective(w))
        slope = gradient(w)
        if np.linalg.norm(slope) < tol:
            return w, history
        w = w - step * slope
    warnings.warn(
        f"gradient descent did not converge in {max_iter} steps",
        RuntimeWarning,
        stacklevel=3,
    )
    return w, history
