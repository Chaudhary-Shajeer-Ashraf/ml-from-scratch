"""Mini-batches for stochastic training."""

from collections.abc import Iterator

import numpy as np
from numpy.typing import NDArray


def minibatches(
    n: int, batch_size: int, rng: np.random.Generator
) -> Iterator[NDArray[np.int64]]:
    """Yield the row numbers of each batch for one pass over n shuffled rows.

    The last batch is smaller when n is not a multiple of batch_size.
    """
    if batch_size < 1:
        raise ValueError(f"batch_size must be at least 1, got {batch_size}")
    order = rng.permutation(n)
    for first in range(0, n, batch_size):
        yield order[first : first + batch_size]
