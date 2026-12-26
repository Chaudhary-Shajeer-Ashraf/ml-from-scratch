"""Principal component analysis, by eigendecomposition or by SVD.

The derivation is in ``docs/derivations/pca.md``.
"""

from typing import Self

import numpy as np

from mlscratch._validation import Array, check_features


class PCA:
    """Principal component analysis.

    Finds the orthogonal directions along which the data varies most. Features are
    centred but not scaled, so standardise them first if their units differ.

    Args:
        n_components: Number of directions to keep, at most the smaller of n and d.
        method: ``"svd"`` decomposes the centred data. ``"eig"`` decomposes its
            covariance matrix, which is less accurate for very small variances.

    Attributes:
        mean_: Mean of each feature.
        components_: Unit directions of shape (n_components, d), largest variance first.
        explained_variance_: Variance of the data along each direction.
        explained_variance_ratio_: The same, as a share of the total variance.
    """

    mean_: Array
    components_: Array
    explained_variance_: Array
    explained_variance_ratio_: Array

    def __init__(self, n_components: int, method: str = "svd") -> None:
        """Store the settings; see the class docstring."""
        if method not in ("eig", "svd"):
            raise ValueError(f"method must be 'eig' or 'svd', got {method!r}")
        self.n_components = n_components
        self.method = method

    def fit(self, x: Array) -> Self:
        """Find the directions from features of shape (n, d)."""
        check_features(x)
        if np.all(x == x[0]):
            raise ValueError("all rows are identical, so there is no variance")
        if not 1 <= self.n_components <= min(x.shape):
            raise ValueError(
                f"n_components must be between 1 and {min(x.shape)}, "
                f"got {self.n_components}"
            )

        self.mean_ = x.mean(axis=0)
        centred = x - self.mean_
        decompose = _decompose_covariance if self.method == "eig" else _decompose_data
        variances, directions = decompose(centred)

        k = self.n_components
        self.components_ = _fix_signs(directions[:k])
        self.explained_variance_ = variances[:k]
        self.explained_variance_ratio_ = variances[:k] / variances.sum()
        return self

    def transform(self, x: Array) -> Array:
        """Return the coordinates of each row along the components, shape (n, k)."""
        self._check_fitted()
        scores: Array = (x - self.mean_) @ self.components_.T
        return scores

    def inverse_transform(self, z: Array) -> Array:
        """Map coordinates of shape (n, k) back to the d original features."""
        self._check_fitted()
        features: Array = z @ self.components_ + self.mean_
        return features

    def _check_fitted(self) -> None:
        if not hasattr(self, "components_"):
            raise RuntimeError("call fit before transforming data")


def _decompose_covariance(centred: Array) -> tuple[Array, Array]:
    """Return variances (largest first) and directions as rows, from X^T X / (n - 1)."""
    covariance = centred.T @ centred / (len(centred) - 1)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    # eigh sorts from small to large. Rounding can make a zero variance negative.
    return np.maximum(eigenvalues[::-1], 0.0), eigenvectors[:, ::-1].T


def _decompose_data(centred: Array) -> tuple[Array, Array]:
    """Return the same as ``_decompose_covariance``, without squaring the data."""
    _, singular_values, directions = np.linalg.svd(centred, full_matrices=False)
    return singular_values**2 / (len(centred) - 1), directions


def _fix_signs(directions: Array) -> Array:
    """Make the largest entry of each direction positive.

    A direction and its opposite are equally valid. A fixed choice makes results
    repeatable, and it is the one that scikit-learn uses.
    """
    largest = np.argmax(np.abs(directions), axis=1)
    signs = np.sign(directions[np.arange(len(directions)), largest])
    fixed: Array = directions * signs[:, np.newaxis]
    return fixed
