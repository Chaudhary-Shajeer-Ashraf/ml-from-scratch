"""Tests for principal component analysis against known answers and scikit-learn."""

from collections.abc import Callable

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from numpy.typing import NDArray
from sklearn.datasets import load_digits, load_iris
from sklearn.decomposition import PCA as SklearnPCA
from sklearn.utils import Bunch

from mlscratch.decomposition import PCA

Array = NDArray[np.float64]

both_methods = pytest.mark.parametrize("method", ["eig", "svd"])


def make_data(seed: int = 0, n: int = 100) -> Array:
    """Return four correlated features that are not centred."""
    rng = np.random.default_rng(seed)
    return rng.normal(size=(n, 4)) @ rng.normal(size=(4, 4)) + 5.0


@both_methods
def test_matches_hand_calculation(method: str) -> None:
    # The points lie on the line y = x, and their variance along it is (2 + 0 + 2) / 2.
    x = np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]])
    model = PCA(n_components=2, method=method).fit(x)
    np.testing.assert_allclose(model.mean_, [1.0, 1.0])
    np.testing.assert_allclose(model.components_[0], np.array([1.0, 1.0]) / np.sqrt(2))
    np.testing.assert_allclose(model.explained_variance_, [2.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(model.explained_variance_ratio_, [1.0, 0.0], atol=1e-12)


@both_methods
@pytest.mark.parametrize(
    ("load", "n_components"),
    [(load_iris, 4), (load_digits, 20)],
    ids=["iris", "digits"],
)
def test_matches_scikit_learn(
    method: str, load: Callable[[], Bunch], n_components: int
) -> None:
    x = load().data
    model = PCA(n_components, method=method).fit(x)
    reference = SklearnPCA(n_components, svd_solver="full").fit(x)
    np.testing.assert_allclose(
        model.explained_variance_, reference.explained_variance_, rtol=1e-8
    )
    np.testing.assert_allclose(
        model.explained_variance_ratio_, reference.explained_variance_ratio_, rtol=1e-8
    )
    np.testing.assert_allclose(model.components_, reference.components_, atol=1e-8)
    np.testing.assert_allclose(model.transform(x), reference.transform(x), atol=1e-6)


@both_methods
@settings(deadline=None, max_examples=50)
@given(seed=st.integers(0, 10_000))
def test_components_are_orthonormal(method: str, seed: int) -> None:
    components = PCA(n_components=3, method=method).fit(make_data(seed)).components_
    np.testing.assert_allclose(components @ components.T, np.eye(3), atol=1e-10)


@both_methods
def test_new_features_are_uncorrelated(method: str) -> None:
    x = make_data()
    model = PCA(n_components=4, method=method).fit(x)
    covariance = np.cov(model.transform(x), rowvar=False)
    np.testing.assert_allclose(
        covariance, np.diag(model.explained_variance_), atol=1e-10
    )
    assert np.all(np.diff(model.explained_variance_) <= 0.0)


@settings(deadline=None, max_examples=50)
@given(seed=st.integers(0, 10_000))
def test_no_other_direction_has_more_variance(seed: int) -> None:
    x = make_data(seed)
    directions = np.random.default_rng(seed + 1).normal(size=(4, 20))
    directions /= np.linalg.norm(directions, axis=0)
    largest = PCA(n_components=1).fit(x).explained_variance_[0]
    assert np.all((x @ directions).var(axis=0, ddof=1) <= largest + 1e-10)


@pytest.mark.parametrize("n_components", [1, 2, 3, 4])
def test_reconstruction_error_is_the_variance_left_out(n_components: int) -> None:
    x = make_data()
    model = PCA(n_components).fit(x)
    error = np.sum((x - model.inverse_transform(model.transform(x))) ** 2)
    left_out = PCA(n_components=4).fit(x).explained_variance_[n_components:].sum()
    assert error / (len(x) - 1) == pytest.approx(left_out, abs=1e-10)


def test_svd_keeps_small_variances_that_the_covariance_matrix_loses() -> None:
    rng = np.random.default_rng(0)
    columns = rng.normal(size=(50, 2))
    left = np.linalg.qr(columns - columns.mean(axis=0))[0]
    rotation = np.array([[0.6, 0.8], [-0.8, 0.6]])
    # The standard deviations differ by a factor of 1e9, so the variances by 1e18.
    x = left * np.array([1.0, 1e-9]) @ rotation
    true_variance = 1e-18 / 49
    svd = PCA(n_components=2, method="svd").fit(x).explained_variance_[1]
    eig = PCA(n_components=2, method="eig").fit(x).explained_variance_[1]
    assert svd == pytest.approx(true_variance, rel=1e-3)
    assert abs(eig - true_variance) > 0.5 * true_variance


@both_methods
def test_works_with_more_features_than_rows(method: str) -> None:
    x = np.random.default_rng(0).normal(size=(5, 20))
    model = PCA(n_components=5, method=method).fit(x)
    # Centring removes one degree of freedom, so four components hold everything.
    assert np.all(model.explained_variance_ >= 0.0)
    assert model.explained_variance_ratio_[:4].sum() == pytest.approx(1.0)
    np.testing.assert_allclose(
        model.inverse_transform(model.transform(x)), x, atol=1e-10
    )


@pytest.mark.parametrize("seed", range(20))
def test_rounding_never_gives_a_negative_variance(seed: int) -> None:
    # The repeated feature makes one variance zero, up to rounding of either sign.
    x = make_data(seed)
    x = np.column_stack([x, x[:, 0]])
    assert np.all(PCA(n_components=5, method="eig").fit(x).explained_variance_ >= 0.0)


@pytest.mark.parametrize(("n", "n_components"), [(100, 0), (100, 5), (3, 4)])
def test_rejects_invalid_number_of_components(n: int, n_components: int) -> None:
    with pytest.raises(ValueError, match="n_components"):
        PCA(n_components).fit(make_data(n=n))


def test_rejects_unknown_method() -> None:
    with pytest.raises(ValueError, match="method"):
        PCA(n_components=1, method="magic")


@pytest.mark.parametrize(
    ("x", "message"),
    [
        (np.ones(3), "shape"),
        (np.ones((0, 2)), "empty"),
        (np.array([[1.0, np.nan], [2.0, 3.0]]), "NaN"),
        (np.ones((3, 2)), "identical"),
        (np.ones((1, 2)), "identical"),
    ],
)
def test_rejects_unusable_data(x: Array, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        PCA(n_components=1).fit(x)


@pytest.mark.parametrize("name", ["transform", "inverse_transform"])
def test_requires_fit(name: str) -> None:
    with pytest.raises(RuntimeError, match="fit"):
        getattr(PCA(n_components=1), name)(np.ones((1, 1)))
