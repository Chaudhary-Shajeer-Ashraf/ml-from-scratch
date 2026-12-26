"""Cluster Iris and Digits, and compare k-means++ with random starting centres."""

import numpy as np
from sklearn.cluster import KMeans as SklearnKMeans
from sklearn.datasets import load_digits, load_iris
from sklearn.metrics import adjusted_rand_score

from mlscratch.clustering import KMeans


def compare_with_scikit_learn() -> None:
    """Print the inertia, and how well clusters agree with labels k-means never saw."""
    print(f"{'':8}{'Inertia':>22}{'Agreement with true labels':>32}")
    print(f"{'':8}{'ours':>11}{'sklearn':>11}{'ours':>20}{'sklearn':>12}")
    for name, data, k in [("Iris", load_iris(), 3), ("Digits", load_digits(), 10)]:
        ours = KMeans(n_clusters=k).fit(data.data)
        reference = SklearnKMeans(k, n_init=10, random_state=0).fit(data.data)
        print(f"{name:8}{ours.inertia_:11.1f}{reference.inertia_:11.1f}", end="")
        print(f"{adjusted_rand_score(data.target, ours.labels_):20.3f}", end="")
        print(f"{adjusted_rand_score(data.target, reference.labels_):12.3f}")
    print("Agreement is the adjusted Rand index: 1 is perfect, 0 is random.")


def compare_starts() -> None:
    """Run each starting method 50 times, without restarts."""
    rng = np.random.default_rng(0)
    grid = 10.0 * np.array([[i, j] for i in range(5) for j in range(5)])
    groups = np.repeat(grid, 20, axis=0) + rng.normal(size=(500, 2))

    print("\nInertia of single runs, over 50 seeds (lower is better)")
    print(f"{'':12}{'Start':12}{'Best':>10}{'Average':>10}{'Worst':>10}{'Steps':>8}")
    for name, x, k in [
        ("25 groups", groups, 25),
        ("Iris", load_iris().data, 3),
        ("Digits", load_digits().data, 10),
    ]:
        for init in ("random", "k-means++"):
            runs = [KMeans(k, init=init, n_init=1, seed=s).fit(x) for s in range(50)]
            inertia = np.array([run.inertia_ for run in runs])
            steps = np.mean([len(run.inertia_history_) - 1 for run in runs])
            print(f"{name:12}{init:12}{inertia.min():10.1f}", end="")
            print(f"{inertia.mean():10.1f}{inertia.max():10.1f}{steps:8.1f}")


def show_number_of_clusters() -> None:
    """Print the inertia on Iris for different numbers of clusters."""
    print("\nIris: inertia for each number of clusters")
    for k in range(1, 7):
        print(f"  {k}: {KMeans(n_clusters=k).fit(load_iris().data).inertia_:.1f}")


if __name__ == "__main__":
    compare_with_scikit_learn()
    compare_starts()
    show_number_of_clusters()
