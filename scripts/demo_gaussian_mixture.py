"""Compare a Gaussian mixture model with k-means and scikit-learn."""

import numpy as np
from sklearn.datasets import load_digits, load_iris
from sklearn.metrics import adjusted_rand_score
from sklearn.mixture import GaussianMixture as SklearnGaussianMixture

from mlscratch.clustering import GaussianMixture, KMeans
from mlscratch.decomposition import PCA


def make_stretched_groups() -> tuple[np.ndarray, np.ndarray]:
    """Return three long, thin, parallel groups and their labels."""
    rng = np.random.default_rng(0)
    labels = np.repeat(np.arange(3), 200)
    x = rng.normal(size=(600, 2)) * np.array([6.0, 0.5])
    x[:, 1] += 4.0 * labels
    return x, labels


def compare_models() -> None:
    """Print how well clusters agree with labels that the models never saw.

    EM can stop at different local optima, so every model runs with 10 seeds.
    """
    iris, digits = load_iris(), load_digits()
    stretched, groups = make_stretched_groups()
    # 64 pixels give too many covariance values to estimate, so compress them first.
    compressed = PCA(n_components=20).fit(digits.data).transform(digits.data)

    print("Agreement with true labels (adjusted Rand index: 1 is perfect, 0 is random)")
    print("Average over 10 seeds, with the lowest and highest value")
    for name, x, labels, k in [
        ("Stretched groups", stretched, groups, 3),
        ("Iris", iris.data, iris.target, 3),
        ("Digits, 20 PCA components", compressed, digits.target, 10),
    ]:
        print(f"\n{name}")
        for model_name, make_model in [
            ("K-means", lambda seed, k=k: KMeans(k, seed=seed)),
            ("Our GMM", lambda seed, k=k: GaussianMixture(k, seed=seed)),
            (
                "sklearn GMM",
                lambda seed, k=k: SklearnGaussianMixture(
                    k, tol=1e-6, max_iter=1000, random_state=seed
                ),
            ),
        ]:
            scores = [
                adjusted_rand_score(labels, make_model(seed).fit(x).predict(x))
                for seed in range(10)
            ]
            print(f"  {model_name:12}{np.mean(scores):6.3f}", end="")
            print(f"  ({min(scores):.3f} to {max(scores):.3f})")


def look_closer_at_iris() -> None:
    """Print the training progress, uncertain points and mistakes on Iris."""
    iris = load_iris()
    model = GaussianMixture(n_components=3).fit(iris.data)
    history = model.log_likelihood_history_
    print(
        f"\nIris: mean log-likelihood from {history[0]:.4f} to {history[-1]:.4f}",
        end="",
    )
    print(f" in {len(history) - 1} EM steps")
    confidence = model.predict_proba(iris.data).max(axis=1)
    print(f"Flowers with a probability below 90%: {np.sum(confidence < 0.9)} of 150")
    print(f"\n{'':12}Component 0  Component 1  Component 2")
    predicted = model.predict(iris.data)
    for species, species_name in enumerate(iris.target_names):
        counts = np.bincount(predicted[iris.target == species], minlength=3)
        print(f"{species_name:12}" + "  ".join(f"{count:11}" for count in counts))


if __name__ == "__main__":
    compare_models()
    look_closer_at_iris()
