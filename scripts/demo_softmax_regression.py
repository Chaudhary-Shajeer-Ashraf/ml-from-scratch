"""Recognise handwritten digits and compare the result with scikit-learn."""

import numpy as np
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression as SklearnLogisticRegression
from sklearn.model_selection import train_test_split

from mlscratch.classification import SoftmaxRegression

ALPHA = 0.001


def main() -> None:
    """Train on 70% of the images and report results on the other 30%."""
    data = load_digits()
    # Pixels range from 0 to 16, so dividing by 16 puts them between 0 and 1.
    x_train, x_test, y_train, y_test = train_test_split(
        data.data / 16.0,
        data.target.astype(np.float64),
        test_size=0.3,
        random_state=42,
        stratify=data.target,
    )
    ours = SoftmaxRegression(alpha=ALPHA, tol=1e-4).fit(x_train, y_train)
    # scikit-learn sums the loss over rows, so its penalty is n times larger.
    reference = SklearnLogisticRegression(
        alpha=ALPHA * len(y_train), max_iter=10_000
    ).fit(x_train, y_train)
    predicted = ours.predict(x_test)

    most_common = np.bincount(y_train.astype(int)).argmax()
    print(f"Images: {len(y_train)} training, {len(y_test)} test\n")
    print(f"Always '{most_common}':  {np.mean(y_test == most_common):.4f} accuracy")
    print(f"Our model:    {np.mean(predicted == y_test):.4f} accuracy")
    print(f"scikit-learn: {reference.score(x_test, y_test):.4f} accuracy")
    print(f"Gradient descent steps: {len(ours.loss_history_) - 1}")

    print("\nDigit  Images  Recognised")
    for digit in range(10):
        mask = y_test == digit
        print(f"{digit:5}{mask.sum():8}{np.mean(predicted[mask] == digit):12.1%}")

    confidence = ours.predict_proba(x_test).max(axis=1)
    wrong = predicted != y_test
    print(f"\nMistakes: {wrong.sum()} of {len(y_test)}")
    print(f"Average confidence when right: {confidence[~wrong].mean():.1%}")
    print(f"Average confidence when wrong: {confidence[wrong].mean():.1%}")


if __name__ == "__main__":
    main()
