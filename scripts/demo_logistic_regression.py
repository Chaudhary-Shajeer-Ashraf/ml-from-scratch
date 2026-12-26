"""Classify breast tumours and compare the result with scikit-learn."""

import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression as SklearnLogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from mlscratch.classification import LogisticRegression

ALPHA = 0.01


def main() -> None:
    """Train on 70% of the data and report results on the other 30%."""
    data = load_breast_cancer()
    # The dataset uses 0 for malignant. We use 1, because it is the class to detect.
    labels = (data.target == 0).astype(np.float64)
    x_train, x_test, y_train, y_test = train_test_split(
        data.data, labels, test_size=0.3, random_state=42, stratify=labels
    )
    scaler = StandardScaler().fit(x_train)
    x_train, x_test = scaler.transform(x_train), scaler.transform(x_test)

    ours = LogisticRegression(alpha=ALPHA).fit(x_train, y_train)
    # scikit-learn sums the loss over rows, so its penalty is n times larger.
    reference = SklearnLogisticRegression(
        alpha=ALPHA * len(y_train), tol=1e-10, max_iter=10_000
    ).fit(x_train, y_train)
    predicted = ours.predict(x_test)

    print(f"Rows: {len(y_train)} training, {len(y_test)} test\n")
    print(f"Always 'benign': {np.mean(y_test == 0):.4f} accuracy")
    print(f"Our model:       {np.mean(predicted == y_test):.4f} accuracy")
    print(f"scikit-learn:    {reference.score(x_test, y_test):.4f} accuracy")
    gap = np.abs(ours.coef_ - reference.coef_[0]).max()
    print(f"Largest weight difference from scikit-learn: {gap:.1e}")

    malignant = y_test == 1
    print(f"\nMalignant tumours found:  {predicted[malignant].sum():.0f}", end="")
    print(f" of {malignant.sum()}")
    print(f"Benign tumours misjudged: {predicted[~malignant].sum():.0f}", end="")
    print(f" of {(~malignant).sum()}")
    print(f"Gradient descent steps:   {len(ours.loss_history_) - 1}")


if __name__ == "__main__":
    main()
