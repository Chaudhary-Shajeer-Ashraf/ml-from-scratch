"""K-means clustering with Lloyd's algorithm and k-means++ starting centres.

The derivation is in ``docs/derivations/k-means.md``.
"""

import warnings
from typing import NamedTuple, Self

import numpy as np
from numpy.typing import NDArray

from mlscratch._validation import Array, check_features

Labels = NDArray[np.int64]


class LloydResult(NamedTuple):
    """The outcome of one run of Lloyd's algorithm."""

    centres: Array
    labels: Labels
    inertia_history: list[float]
    converged: bool


def _squared_distances(x: Array, centres: Array) -> Array:
    """Return the squared distance from each row to each centre, shape (n, k)."""
    # Small integers, such as uint8 pixels, would overflow in the subtraction or square.
    centres = centres.astype(np.float64)
    return np.stack([np.sum((x - centre) ** 2, axis=1) for centre in centres], axis=1)


def _update_centres(x: Array, labels: Labels, distances: Array) -> Array:
    """Move each centre to the mean of its points.

    A centre without points moves to the point that is farthest from its own centre.
    """
    k = distances.shape[1]
    centres = np.empty((k, x.shape[1]))
    farthest_first = iter(np.argsort(-distances.min(axis=1)))
    for j in range(k):
        members = x[labels == j]
        centres[j] = members.mean(axis=0) if len(members) else x[next(farthest_first)]
    return centres


def lloyd(x: Array, start: Array, max_iter: int) -> LloydResult:
    """Alternate between assigning points and moving centres until nothing changes.

    Args:
        x: Points of shape (n, d).
        start: Starting centres of shape (k, d), with k at most n.
        max_iter: Maximum number of times the centres move.

    Returns:
        The centres, the cluster of each point, the inertia after each assignment, and
        whether the assignments stopped changing.
    """
    if len(start) > len(x):
        raise ValueError(f"got {len(start)} centres for only {len(x)} points")
    centres = start
    distances = _squared_distances(x, centres)
    labels = distances.argmin(axis=1)
    history = [float(distances.min(axis=1).sum())]
    for _ in range(max_iter):
        centres = _update_centres(x, labels, distances)
        distances = _squared_distances(x, centres)
        new_labels = distances.argmin(axis=1)
        history.append(float(distances.min(axis=1).sum()))
        if np.array_equal(new_labels, labels):
            return LloydResult(centres, labels, history, converged=True)
        labels = new_labels
    return LloydResult(centres, labels, history, converged=False)


def k_means_plus_plus(x: Array, n_clusters: int, rng: np.random.Generator) -> Array:
    """Choose starting centres that are spread out over the data.

    The first is a random point. Each next one is a point drawn with probability
    proportional to its squared distance from the nearest centre chosen so far.
    """
    centres = [x[rng.integers(len(x))]]
    for _ in range(n_clusters - 1):
        nearest = _squared_distances(x, np.array(centres)).min(axis=1)
        centres.append(x[rng.choice(len(x), p=nearest / nearest.sum())])
    return np.array(centres)


class KMeans:
    """K-means clustering.

    Minimises the inertia, the sum of squared distances from each point to the centre of
    its cluster. Features should be on similar scales.

    Args:
        n_clusters: Number of clusters.
        init: ``"k-means++"`` spreads the starting centres out; ``"random"`` picks
            random points.
        n_init: Number of runs from different starts. The one with the lowest inertia is
            kept.
        max_iter: Maximum number of times the centres move in one run.
        seed: Seed for the random starts.

    Attributes:
        centres_: Cluster centres of shape (n_clusters, d).
        labels_: Cluster of each training point.
        inertia_: Inertia of the best run.
        inertia_history_: Inertia after each assignment in the best run.
    """

    centres_: Array
    labels_: Labels
    inertia_: float
    inertia_history_: list[float]

    def __init__(
        self,
        n_clusters: int,
        init: str = "k-means++",
        n_init: int = 10,
        max_iter: int = 300,
        seed: int = 0,
    ) -> None:
        """Store the settings; see the class docstring."""
        if init not in ("k-means++", "random"):
            raise ValueError(f"init must be 'k-means++' or 'random', got {init!r}")
        for name, value in [
            ("n_clusters", n_clusters),
            ("n_init", n_init),
            ("max_iter", max_iter),
        ]:
            if value < 1:
                raise ValueError(f"{name} must be at least 1, got {value}")
        self.n_clusters = n_clusters
        self.init = init
        self.n_init = n_init
        self.max_iter = max_iter
        self.seed = seed

    def fit(self, x: Array) -> Self:
        """Find clusters in points of shape (n, d)."""
        check_features(x)
        distinct = len(np.unique(x, axis=0))
        if distinct < self.n_clusters:
            raise ValueError(
                f"{self.n_clusters} clusters need at least as many distinct points, "
                f"got {distinct}"
            )

        rng = np.random.default_rng(self.seed)
        runs = [
            lloyd(x, self._choose_start(x, rng), self.max_iter)
            for _ in range(self.n_init)
        ]
        best = min(runs, key=lambda run: run.inertia_history[-1])
        if not best.converged:
            warnings.warn(
                f"k-means did not converge in {self.max_iter} steps",
                RuntimeWarning,
                stacklevel=2,
            )
        self.centres_ = best.centres
        self.labels_ = best.labels
        self.inertia_history_ = best.inertia_history
        self.inertia_ = best.inertia_history[-1]
        return self

    def predict(self, x: Array) -> Labels:
        """Return the cluster with the nearest centre for each row."""
        if not hasattr(self, "centres_"):
            raise RuntimeError("call fit before predict")
        return _squared_distances(x, self.centres_).argmin(axis=1)

    def _choose_start(self, x: Array, rng: np.random.Generator) -> Array:
        if self.init == "k-means++":
            return k_means_plus_plus(x, self.n_clusters, rng)
        start: Array = x[rng.choice(len(x), size=self.n_clusters, replace=False)]
        return start
