"""Input checks shared by all supervised models."""

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]


def check_training_data(x: Array, y: Array) -> None:
    """Raise an error unless x and y are usable for training.

    x must have shape (n, d) and y shape (n,). Neither may be empty, or contain NaN or
    infinite values, because some models would return wrong weights without any error.
    """
    if x.ndim != 2 or y.shape != (x.shape[0],):
        raise ValueError(
            f"expected shapes (n, d) and (n,), got {x.shape} and {y.shape}"
        )
    if x.size == 0:
        raise ValueError(f"training data is empty, got shape {x.shape}")
    if not (np.isfinite(x).all() and np.isfinite(y).all()):
        raise ValueError("training data contains NaN or infinite values")
