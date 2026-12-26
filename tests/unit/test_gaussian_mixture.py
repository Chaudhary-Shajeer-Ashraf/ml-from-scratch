"""Tests for the Gaussian mixture model against known answers and libraries."""

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from numpy.typing import NDArray
from scipy.stats import multivariate_normal
from sklearn.datasets import load_iris
from sklearn.mixture import GaussianMixture as SklearnGaussianMixture

from mlscratch.clustering import (
    GaussianMixture,
    KMeans,
    gaussian_log_density,
    m_step,
)

Array = NDArray[np.float64]

WEIGHTS = np.array([0.5, 0.3, 0.2])
MEANS = np.array([[0.0, 0.0], [5.0, 0.0], [0.0, 6.0]])
COVARIANCES = np.array(
    [[[1.0, 0.6], [0.6, 1.0]], [[0.5, 0.0], [0.0, 2.0]], [[1.5, -0.5], [-0.5, 0.5]]]
)


def make_data(seed: int = 0, n: int = 200) -> Array:
    """Draw points from the three Gaussians above."""
    rng = np.random.default_rng(seed)
    component = rng.choice(3, size=n, p=WEIGHTS)
    factors = np.linalg.cholesky(COVARIANCES)[component]
    noise = np.einsum("nij,nj->ni", factors, rng.normal(size=(n, 2)))
    return MEANS[component] + noise


def test_log_density_matches_scipy() -> None:
    x = make_data(n=50)
    ours = gaussian_log_density(x, MEANS, COVARIANCES)
    for j in range(3):
        reference = multivariate_normal(MEANS[j], COVARIANCES[j]).logpdf(x)
        np.testing.assert_allclose(ours[:, j], reference)


def test_m_step_matches_hand_calculation() -> None:
    x = np.array([[0.0], [2.0], [4.0]])
    probabilities = np.array([[1.0, 0.0], [0.5, 0.5], [0.0, 1.0]])
    weights, means, covariances = m_step(x, probabilities, 0.0)
    # Each component holds 1.5 points. The first has mean (0 + 0.5 * 2) / 1.5 = 2/3 and
    # variance (4/9 + 0.5 * 16/9) / 1.5 = 8/9.
    np.testing.assert_allclose(weights, [0.5, 0.5])
    np.testing.assert_allclose(means, [[2 / 3], [10 / 3]])
    np.testing.assert_allclose(covariances, [[[8 / 9]], [[8 / 9]]])


def test_m_step_survives_a_component_without_points() -> None:
    x = np.array([[0.0], [2.0]])
    result = m_step(x, np.array([[1.0, 0.0], [1.0, 0.0]]), 1e-6)
    assert all(np.all(np.isfinite(values)) for values in result)


def test_one_component_gives_the_sample_mean_and_covariance() -> None:
    x = make_data()
    model = GaussianMixture(n_components=1, regularisation=0.0).fit(x)
    np.testing.assert_allclose(model.weights_, [1.0])
    np.testing.assert_allclose(model.means_[0], x.mean(axis=0))
    np.testing.assert_allclose(
        model.covariances_[0], np.cov(x, rowvar=False, bias=True)
    )


@pytest.mark.filterwarnings("ignore:.*did not converge")
@pytest.mark.parametrize("data", ["synthetic", "iris"])
def test_matches_scikit_learn_after_the_same_number_of_steps(data: str) -> None:
    x = make_data() if data == "synthetic" else load_iris().data
    ours = GaussianMixture(n_components=3, max_iter=30, tol=0.0).fit(x)
    start = np.eye(3)[KMeans(n_clusters=3).fit(x).labels_]
    weights, means, covariances = m_step(x, start, 1e-6)
    reference = SklearnGaussianMixture(
        3,
        weights_init=weights,
        means_init=means,
        precisions_init=np.linalg.inv(covariances),
        max_iter=30,
        tol=0.0,
        reg_covar=1e-6,
    ).fit(x)
    np.testing.assert_allclose(ours.weights_, reference.weights_, atol=1e-7)
    np.testing.assert_allclose(ours.means_, reference.means_, atol=1e-6)
    np.testing.assert_allclose(ours.covariances_, reference.covariances_, atol=1e-6)
    np.testing.assert_allclose(
        ours.predict_proba(x), reference.predict_proba(x), atol=1e-6
    )
    assert ours.score(x) == pytest.approx(reference.score(x))


@pytest.mark.filterwarnings("ignore:.*did not converge")
@settings(deadline=None, max_examples=50)
@given(seed=st.integers(0, 10_000), k=st.integers(1, 4))
def test_log_likelihood_never_decreases(seed: int, k: int) -> None:
    model = GaussianMixture(k, regularisation=0.0, max_iter=100, tol=0.0, seed=seed)
    history = model.fit(make_data(seed)).log_likelihood_history_
    assert len(history) > 1
    assert np.all(np.diff(history) >= -1e-10)


def test_numerical_gradient_is_zero_at_the_solution() -> None:
    x = make_data()
    model = GaussianMixture(3, regularisation=0.0, max_iter=5000, tol=1e-14).fit(x)
    step = 1e-5
    for index in np.ndindex(3, 2):
        values = []
        for sign in (1, -1):
            means = model.means_.copy()
            means[index] += sign * step
            density = np.exp(gaussian_log_density(x, means, model.covariances_))
            values.append(np.mean(np.log(density @ model.weights_)))
        assert (values[0] - values[1]) / (2 * step) == pytest.approx(0.0, abs=1e-5)


def test_recovers_the_true_parameters() -> None:
    model = GaussianMixture(n_components=3).fit(make_data(n=5000))
    order = [int(np.argmin(np.sum((model.means_ - m) ** 2, axis=1))) for m in MEANS]
    np.testing.assert_allclose(model.weights_[order], WEIGHTS, atol=0.03)
    np.testing.assert_allclose(model.means_[order], MEANS, atol=0.15)
    np.testing.assert_allclose(model.covariances_[order], COVARIANCES, atol=0.15)


def test_history_ends_with_the_score_of_the_final_model() -> None:
    x = make_data()
    model = GaussianMixture(n_components=2).fit(x)
    assert model.log_likelihood_history_[-1] == pytest.approx(model.score(x), abs=1e-12)


@pytest.mark.filterwarnings("error")
def test_probabilities_are_stable_far_from_all_components() -> None:
    model = GaussianMixture(n_components=3).fit(make_data())
    probabilities = model.predict_proba(np.array([[1e4, -1e4], [0.0, 0.0]]))
    np.testing.assert_allclose(probabilities.sum(axis=1), 1.0)
    assert np.all((probabilities >= 0.0) & (probabilities <= 1.0))


def test_seed_changes_the_start() -> None:
    x = make_data()
    first_means = {
        tuple(GaussianMixture(3, seed=seed).fit(x).means_[0].round(3))
        for seed in range(5)
    }
    assert len(first_means) > 1


def test_predict_returns_the_most_probable_component() -> None:
    x = make_data()
    model = GaussianMixture(n_components=3).fit(x)
    np.testing.assert_array_equal(
        model.predict(x), model.predict_proba(x).argmax(axis=1)
    )


def test_regularisation_stops_a_component_from_collapsing() -> None:
    # Twenty copies of one point have no variance, so the density could grow forever.
    x = np.vstack([make_data(n=50), np.full((20, 2), 30.0)])
    with pytest.raises(ValueError, match="regularisation"):
        GaussianMixture(n_components=2, regularisation=0.0).fit(x)
    model = GaussianMixture(n_components=2, regularisation=1e-3).fit(x)
    assert np.min(np.linalg.eigvalsh(model.covariances_)) == pytest.approx(1e-3)


def test_a_failed_fit_leaves_the_model_unfitted() -> None:
    x = make_data()
    model = GaussianMixture(n_components=2, regularisation=0.0).fit(x)
    with pytest.raises(ValueError, match="regularisation"):
        model.fit(np.column_stack([x, np.ones(len(x))]))
    with pytest.raises(RuntimeError, match="fit"):
        model.predict(x)


def test_warns_when_not_converged() -> None:
    with pytest.warns(RuntimeWarning, match="did not converge"):
        GaussianMixture(n_components=2, max_iter=1).fit(make_data())


@pytest.mark.parametrize(
    ("settings", "message"),
    [
        ({"n_components": 0}, "n_components"),
        ({"n_components": 1, "max_iter": 0}, "max_iter"),
        ({"n_components": 1, "regularisation": -1.0}, "regularisation"),
    ],
)
def test_rejects_invalid_settings(settings: dict, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        GaussianMixture(**settings)


def test_rejects_missing_values() -> None:
    with pytest.raises(ValueError, match="NaN"):
        GaussianMixture(n_components=1).fit(np.array([[1.0], [np.nan]]))


@pytest.mark.parametrize("name", ["predict", "predict_proba", "score"])
def test_requires_fit(name: str) -> None:
    with pytest.raises(RuntimeError, match="fit"):
        getattr(GaussianMixture(n_components=1), name)(np.ones((1, 1)))
