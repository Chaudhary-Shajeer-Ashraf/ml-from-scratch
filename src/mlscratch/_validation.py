"""Input checks shared by all supervised models."""

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]


def check_shapes(x: Array, y: Array) -> None:
    """Raise an error unless x has shape (n, d) and y has shape (n,)."""
    if x.ndim != 2 or y.shape != (x.shape[0],):
        raise ValueError(
            f"expected shapes (n, d) and (n,), got {x.shape} and {y.shape}"
        )
