"""Input checks shared by the models."""

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]


def check_features(x: Array) -> None:
    """Raise an error unless x has shape (n, d), is not empty and is finite."""
    if x.ndim != 2:
        raise ValueError(f"expected features of shape (n, d), got {x.shape}")
    if x.size == 0:
        raise ValueError(f"training data is empty, got shape {x.shape}")
    if not np.isfinite(x).all():
        raise ValueError("training data contains NaN or infinite values")


def check_training_data(x: Array, y: Array) -> None:
    """Raise an error unless x and y are usable for training.

    x must have shape (n, d) and y shape (n,). Neither may be empty, or contain NaN or
    infinite values, because some models would return wrong weights without any error.
    """
    check_features(x)
    if y.shape != (x.shape[0],):
        raise ValueError(f"expected targets of shape ({x.shape[0]},), got {y.shape}")
    if not np.isfinite(y).all():
        raise ValueError("training data contains NaN or infinite values")
