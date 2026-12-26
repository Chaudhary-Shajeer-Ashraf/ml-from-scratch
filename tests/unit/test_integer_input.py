"""Tests that small integer types, such as image pixels, do not overflow."""

import numpy as np
import pytest
from numpy.typing import NDArray

from mlscratch.classification import LogisticRegression, SoftmaxRegression
from mlscratch.clustering import GaussianMixture, KMeans, lloyd
from mlscratch.decomposition import PCA
from mlscratch.linear_models import LassoRegression, LinearRegression, RidgeRegression
from mlscratch.linear_models._base import LinearModel


def make_pixels() -> NDArray[np.uint8]:
    """Return two groups of points that use the whole range from 0 to 255."""
    rng = np.random.default_rng(0)
    low, high = rng.integers(0, 120, (30, 3)), rng.integers(100, 256, (30, 3))
    return np.vstack([low, high]).astype(np.uint8)


def test_squared_distances_do_not_overflow() -> None:
    x = np.array([[0], [200]], dtype=np.uint8)
    result = lloyd(x, start=x[:1], max_iter=1)
    assert result.inertia_history[0] == 200.0**2


@pytest.mark.parametrize("init", ["k-means++", "random"])
def test_k_means_gives_the_same_result_as_for_floats(init: str) -> None:
    x = make_pixels()
    for seed in range(5):
        ours = KMeans(4, init=init, n_init=1, seed=seed).fit(x)
        reference = KMeans(4, init=init, n_init=1, seed=seed).fit(x.astype(float))
        np.testing.assert_allclose(ours.inertia_history_, reference.inertia_history_)
        np.testing.assert_array_equal(ours.labels_, reference.labels_)


def test_other_unsupervised_models_give_the_same_result_as_for_floats() -> None:
    x = make_pixels()
    np.testing.assert_allclose(
        PCA(2).fit(x).transform(x), PCA(2).fit(x.astype(float)).transform(x)
    )
    np.testing.assert_allclose(
        GaussianMixture(2).fit(x).predict_proba(x),
        GaussianMixture(2).fit(x.astype(float)).predict_proba(x),
    )


@pytest.mark.parametrize(
    "model",
    [
        LinearRegression(),
        LinearRegression(method="gd"),
        RidgeRegression(),
        LassoRegression(),
        LogisticRegression(max_iter=200),
        SoftmaxRegression(max_iter=200),
    ],
    ids=["normal", "gd", "ridge", "lasso", "logistic", "softmax"],
)
@pytest.mark.filterwarnings("ignore:.*did not converge")
def test_supervised_models_give_the_same_result_as_for_floats(
    model: LinearModel | LogisticRegression | SoftmaxRegression,
) -> None:
    x, y = make_pixels(), np.repeat([0, 1], 30).astype(np.uint8)
    integer_weights = model.fit(x, y).coef_
    float_weights = model.fit(x.astype(float), y.astype(float)).coef_
    np.testing.assert_allclose(integer_weights, float_weights)
