"""Tests for k-means against known answers and scikit-learn."""

from collections.abc import Callable

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from numpy.typing import NDArray
from sklearn.cluster import KMeans as SklearnKMeans
from sklearn.datasets import load_digits, load_iris
from sklearn.utils import Bunch

from mlscratch.clustering import KMeans, k_means_plus_plus, lloyd

Array = NDArray[np.float64]

LINE = np.array([[0.0], [1.0], [10.0], [11.0]])


def make_grid(seed: int = 0) -> tuple[Array, NDArray[np.int64]]:
    """Return 25 small, well separated groups of 20 points, and their labels."""
    rng = np.random.default_rng(seed)
    labels = np.repeat(np.arange(25), 20)
    centres = 10.0 * np.array([[i, j] for i in range(5) for j in range(5)])
    return centres[labels] + rng.normal(size=(500, 2)), labels


def test_lloyd_matches_hand_calculation() -> None:
    result = lloyd(LINE, start=np.array([[0.0], [1.0]]), max_iter=10)
    # First, 1, 10 and 11 join the second centre, which moves to 22/3. Then 1 changes
    # sides, and the centres become 0.5 and 10.5.
    np.testing.assert_allclose(result.centres, [[0.5], [10.5]])
    np.testing.assert_array_equal(result.labels, [0, 0, 1, 1])
    np.testing.assert_allclose(result.inertia_history, [181.0, 194 / 9, 1.0])
    assert result.converged


@pytest.mark.parametrize(
    ("load", "k"), [(load_iris, 3), (load_digits, 10)], ids=["iris", "digits"]
)
def test_lloyd_matches_scikit_learn(load: Callable[[], Bunch], k: int) -> None:
    x = load().data
    start = x[np.random.default_rng(0).choice(len(x), size=k, replace=False)]
    ours = lloyd(x, start, max_iter=300)
    reference = SklearnKMeans(k, init=start, n_init=1, tol=0.0).fit(x)
    np.testing.assert_allclose(ours.centres, reference.cluster_centers_, atol=1e-8)
    np.testing.assert_array_equal(ours.labels, reference.labels_)
    assert ours.inertia_history[-1] == pytest.approx(reference.inertia_)


@settings(deadline=None, max_examples=50)
@given(seed=st.integers(0, 10_000), k=st.integers(1, 10))
def test_inertia_never_increases(seed: int, k: int) -> None:
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(60, 2))
    # Starting far away leaves clusters empty, which must not raise the inertia either.
    result = lloyd(x, start=rng.normal(scale=10.0, size=(k, 2)), max_iter=300)
    assert result.converged
    assert np.all(np.diff(result.inertia_history) <= 1e-9)


@settings(deadline=None, max_examples=25)
@given(seed=st.integers(0, 10_000))
def test_result_is_a_fixed_point(seed: int) -> None:
    x = np.random.default_rng(seed).normal(size=(60, 2))
    model = KMeans(n_clusters=4, n_init=1, seed=seed).fit(x)
    distances = np.linalg.norm(x[:, np.newaxis] - model.centres_, axis=2)
    np.testing.assert_array_equal(model.labels_, distances.argmin(axis=1))
    for j in range(4):
        np.testing.assert_allclose(
            model.centres_[j], x[model.labels_ == j].mean(axis=0), atol=1e-12
        )
    assert model.inertia_ == pytest.approx(np.sum(distances.min(axis=1) ** 2))


def test_empty_clusters_get_the_farthest_points() -> None:
    start = np.array([[5.2], [1000.0], [2000.0]])
    # The first centre takes every point. The points farthest from it are 11, then 0.
    result = lloyd(LINE, start, max_iter=1)
    np.testing.assert_allclose(result.centres, [[5.5], [11.0], [0.0]])


def test_random_start_never_picks_a_point_twice() -> None:
    for seed in range(20):
        model = KMeans(n_clusters=4, init="random", n_init=1, seed=seed).fit(LINE)
        assert model.inertia_history_[0] == 0.0


def test_plus_plus_picks_points_in_proportion_to_squared_distance() -> None:
    x = np.array([[0.0], [1.0], [3.0]])
    rng = np.random.default_rng(0)
    pairs = [k_means_plus_plus(x, 2, rng)[:, 0].sum() for _ in range(5000)]
    # Each first point has probability 1/3. After 0, the others have weights 1 and 9.
    # After 1, the weights are 1 and 4. After 3, they are 9 and 4.
    expected = {
        1.0: (1 / 10 + 1 / 5) / 3,
        3.0: (9 / 10 + 9 / 13) / 3,
        4.0: (4 / 5 + 4 / 13) / 3,
    }
    for total, probability in expected.items():
        assert np.mean(np.isclose(pairs, total)) == pytest.approx(probability, abs=0.03)


def test_plus_plus_uses_the_nearest_centre_chosen_so_far() -> None:
    # Two repeated points and one other point: the third choice has distance zero only
    # if every earlier centre counts.
    x = np.array([[0.0], [0.0], [5.0], [5.0], [9.0]])
    for seed in range(50):
        centres = k_means_plus_plus(x, 3, np.random.default_rng(seed))
        np.testing.assert_array_equal(np.sort(centres[:, 0]), [0.0, 5.0, 9.0])


def test_plus_plus_beats_random_starts_on_many_groups() -> None:
    x, _ = make_grid()
    mean_inertia = {
        init: np.mean(
            [KMeans(25, init=init, n_init=1, seed=s).fit(x).inertia_ for s in range(20)]
        )
        for init in ("k-means++", "random")
    }
    assert mean_inertia["k-means++"] < 0.7 * mean_inertia["random"]


def test_finds_well_separated_groups() -> None:
    x, true_labels = make_grid()
    model = KMeans(n_clusters=25, n_init=50).fit(x)
    pairs = set(zip(true_labels.tolist(), model.labels_.tolist(), strict=True))
    assert len(pairs) == 25


def test_keeps_the_best_of_several_runs() -> None:
    x, _ = make_grid()
    one = KMeans(n_clusters=25, n_init=1, seed=0).fit(x).inertia_
    many = KMeans(n_clusters=25, n_init=10, seed=0).fit(x).inertia_
    assert many < one


def test_same_seed_gives_the_same_result() -> None:
    x, _ = make_grid()
    first, second = (KMeans(n_clusters=5, seed=3).fit(x).centres_ for _ in range(2))
    np.testing.assert_array_equal(first, second)


def test_predict_returns_the_nearest_centre() -> None:
    model = KMeans(n_clusters=2).fit(LINE)
    np.testing.assert_array_equal(model.predict(LINE), model.labels_)
    low, high = model.predict(np.array([[-5.0], [50.0]]))
    assert low == model.labels_[0]
    assert high == model.labels_[3]


def test_warns_when_not_converged() -> None:
    x = np.random.default_rng(0).normal(size=(200, 2))
    with pytest.warns(RuntimeWarning, match="did not converge"):
        model = KMeans(n_clusters=8, n_init=1, max_iter=1).fit(x)
    np.testing.assert_array_equal(model.predict(x), model.labels_)


@pytest.mark.parametrize(
    ("settings", "message"),
    [
        ({"n_clusters": 0}, "n_clusters"),
        ({"n_clusters": 2, "init": "magic"}, "init"),
        ({"n_clusters": 2, "n_init": 0}, "n_init"),
        ({"n_clusters": 2, "max_iter": 0}, "max_iter"),
    ],
)
def test_rejects_invalid_settings(settings: dict, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        KMeans(**settings)


def test_rejects_more_clusters_than_distinct_points() -> None:
    with pytest.raises(ValueError, match="distinct"):
        KMeans(n_clusters=3).fit(np.array([[1.0], [1.0], [2.0]]))


def test_lloyd_rejects_more_centres_than_points() -> None:
    with pytest.raises(ValueError, match="centres"):
        lloyd(LINE[:2], start=100.0 + LINE, max_iter=10)


def test_rejects_missing_values() -> None:
    with pytest.raises(ValueError, match="NaN"):
        KMeans(n_clusters=1).fit(np.array([[1.0], [np.nan]]))


def test_predict_requires_fit() -> None:
    with pytest.raises(RuntimeError, match="fit"):
        KMeans(n_clusters=1).predict(np.ones((1, 1)))
