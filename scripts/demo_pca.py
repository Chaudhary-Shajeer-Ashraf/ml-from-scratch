"""Compress Iris and Digits with PCA and compare the result with scikit-learn."""

import numpy as np
from sklearn.datasets import load_digits, load_iris
from sklearn.decomposition import PCA as SklearnPCA
from sklearn.model_selection import train_test_split

from mlscratch.decomposition import PCA


def show_iris() -> None:
    """Print the variance along each direction for all three implementations."""
    x = load_iris().data
    print("Iris: share of the variance along each of the 4 directions")
    for name, model in [
        ("Eigenvectors", PCA(n_components=4, method="eig")),
        ("SVD", PCA(n_components=4, method="svd")),
        ("scikit-learn", SklearnPCA(n_components=4)),
    ]:
        shares = model.fit(x).explained_variance_ratio_
        print(f"  {name:13}" + "".join(f"{share:9.4%}" for share in shares))


def show_digits() -> None:
    """Fit on 70% of the images and measure what is lost on the other 30%."""
    # Pixels range from 0 to 16, so dividing by 16 puts them between 0 and 1.
    x_train, x_test = train_test_split(
        load_digits().data / 16.0, test_size=0.3, random_state=42
    )
    full = PCA(n_components=64).fit(x_train)
    kept = np.cumsum(full.explained_variance_ratio_)
    total = np.sum((x_test - full.mean_) ** 2)

    print(f"\nDigits: {len(x_train)} training and {len(x_test)} test images, 64 pixels")
    print("  Numbers per image   Variance kept (training)   Variance kept (test)")
    for k in (1, 2, 5, 10, 20, 40, 64):
        model = PCA(n_components=k).fit(x_train)
        restored = model.inverse_transform(model.transform(x_test))
        test_share = 1 - np.sum((x_test - restored) ** 2) / total
        print(f"  {k:17}{kept[k - 1]:27.1%}{test_share:23.1%}")
    for target in (0.90, 0.95):
        print(f"  {target:.0%} of the training variance needs", end=" ")
        print(f"{np.argmax(kept >= target) + 1} numbers")


if __name__ == "__main__":
    show_iris()
    show_digits()
