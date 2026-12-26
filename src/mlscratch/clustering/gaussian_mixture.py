"""Gaussian mixture model, trained with the expectation-maximisation (EM) algorithm.

The derivation is in ``docs/derivations/gaussian-mixture.md``.
"""

import warnings
from typing import Self

import numpy as np

from mlscratch._validation import Array, check_features
from mlscratch.clustering.k_means import KMeans, Labels


def gaussian_log_density(x: Array, means: Array, covariances: Array) -> Array:
    """Return the log density of each row under each Gaussian, shape (n, k).

    Args:
        x: Points of shape (n, d).
        means: Means of shape (k, d).
        covariances: Covariance matrices of shape (k, d, d).
    """
    log_density = np.empty((len(x), len(means)))
    for j, (mean, covariance) in enumerate(zip(means, covariances, strict=True)):
        # With S = L L^T, the squared distance (x - m)^T S^-1 (x - m) is the squared
        # length of L^-1 (x - m), and log det S is twice the log of the diagonal of L.
        factor = np.linalg.cholesky(covariance)
        scaled = np.linalg.solve(factor, (x - mean).T)
        log_determinant = 2.0 * np.sum(np.log(np.diag(factor)))
        log_density[:, j] = -0.5 * (
            x.shape[1] * np.log(2.0 * np.pi)
            + log_determinant
            + np.sum(scaled**2, axis=0)
        )
    return log_density


def m_step(
    x: Array, probabilities: Array, regularisation: float
) -> tuple[Array, Array, Array]:
    """Return the weights, means and covariances that fit the given probabilities.

    Args:
        x: Points of shape (n, d).
        probabilities: Probability of each component for each point, shape (n, k).
        regularisation: Value added to the diagonal of every covariance matrix.
    """
    # The tiny extra count avoids dividing by zero when a component has no points.
    counts = probabilities.sum(axis=0) + 10 * np.finfo(np.float64).eps
    means = probabilities.T @ x / counts[:, np.newaxis]
    covariances = np.empty((len(counts), x.shape[1], x.shape[1]))
    for j, mean in enumerate(means):
        centred = x - mean
        covariances[j] = (probabilities[:, j] * centred.T) @ centred / counts[j]
        covariances[j] += regularisation * np.eye(x.shape[1])
    return counts / counts.sum(), means, covariances


class GaussianMixture:
    """Gaussian mixture model with a full covariance matrix for each component.

    Maximises the likelihood with EM, starting from the clusters found by k-means.

    Args:
        n_components: Number of Gaussians.
        regularisation: Value added to the diagonal of every covariance matrix, zero or
            more. It stops a component from collapsing onto a single point.
        max_iter: Maximum number of EM steps.
        tol: Training stops when the mean log-likelihood changes by less than this.
        seed: Seed for the k-means start.

    Attributes:
        weights_: Share of each component, shape (k,).
        means_: Means of shape (k, d).
        covariances_: Covariance matrices of shape (k, d, d).
        log_likelihood_history_: Mean log-likelihood per point at the start and after
            each EM step.
    """

    weights_: Array
    means_: Array
    covariances_: Array
    log_likelihood_history_: list[float]

    def __init__(
        self,
        n_components: int,
        regularisation: float = 1e-6,
        max_iter: int = 1000,
        tol: float = 1e-6,
        seed: int = 0,
    ) -> None:
        """Store the settings; see the class docstring."""
        for name, value in [("n_components", n_components), ("max_iter", max_iter)]:
            if value < 1:
                raise ValueError(f"{name} must be at least 1, got {value}")
        if regularisation < 0:
            raise ValueError(
                f"regularisation must not be negative, got {regularisation}"
            )
        self.n_components = n_components
        self.regularisation = regularisation
        self.max_iter = max_iter
        self.tol = tol
        self.seed = seed

    def fit(self, x: Array) -> Self:
        """Fit the mixture to points of shape (n, d)."""
        check_features(x)
        labels = KMeans(self.n_components, seed=self.seed).fit(x).labels_
        self._update(x, np.eye(self.n_components)[labels])
        try:
            self._run_em(x)
        except np.linalg.LinAlgError as error:
            del self.weights_  # Marks the model as not fitted.
            raise ValueError(
                "a covariance matrix is singular; use a larger regularisation"
            ) from error
        return self

    def predict_proba(self, x: Array) -> Array:
        """Return the probability of each component for each row, shape (n, k)."""
        return self._e_step(x)[0]

    def predict(self, x: Array) -> Labels:
        """Return the most probable component for each row."""
        return self.predict_proba(x).argmax(axis=1)

    def score(self, x: Array) -> float:
        """Return the mean log-likelihood per row."""
        return self._e_step(x)[1]

    def _run_em(self, x: Array) -> None:
        probabilities, log_likelihood = self._e_step(x)
        self.log_likelihood_history_ = [log_likelihood]
        for _ in range(self.max_iter):
            self._update(x, probabilities)
            probabilities, log_likelihood = self._e_step(x)
            self.log_likelihood_history_.append(log_likelihood)
            if abs(log_likelihood - self.log_likelihood_history_[-2]) < self.tol:
                return
        warnings.warn(
            f"EM did not converge in {self.max_iter} steps",
            RuntimeWarning,
            stacklevel=3,
        )

    def _update(self, x: Array, probabilities: Array) -> None:
        self.weights_, self.means_, self.covariances_ = m_step(
            x, probabilities, self.regularisation
        )

    def _e_step(self, x: Array) -> tuple[Array, float]:
        """Return the component probabilities and the mean log-likelihood."""
        if not hasattr(self, "weights_"):
            raise RuntimeError("call fit first")
        # log of (weight * density), whose sum over components is the likelihood.
        log_joint = np.log(self.weights_) + gaussian_log_density(
            x, self.means_, self.covariances_
        )
        # Subtracting the largest value keeps exp from rounding every term to zero.
        largest = log_joint.max(axis=1, keepdims=True)
        scaled = np.exp(log_joint - largest)
        total = scaled.sum(axis=1, keepdims=True)
        probabilities: Array = scaled / total
        return probabilities, float(np.mean(largest + np.log(total)))
