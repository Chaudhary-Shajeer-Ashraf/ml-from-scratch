"""Ridge regression: least squares with a penalty on large weights.

The derivation is in ``docs/derivations/ridge-regression.md``.
"""

import numpy as np

from mlscratch._validation import Array
from mlscratch.linear_models._base import LinearModel


class RidgeRegression(LinearModel):
    """Ridge regression with an unpenalised intercept, solved in closed form.

    Minimises ``||y - Xw - b||^2 + alpha * ||w||^2``, the same objective as
    scikit-learn. The penalty depends on the scale of each feature, so features should
    usually be standardised first.

    Args:
        alpha: Penalty strength. Must be positive. Larger values shrink weights more.

    Attributes:
        coef_: Learned weights, one per feature.
        intercept_: Learned intercept.
    """

    def __init__(self, alpha: float = 1.0) -> None:
        """Store the settings; see the class docstring."""
        if alpha <= 0:
            raise ValueError(f"alpha must be positive, got {alpha}")
        self.alpha = alpha

    def _solve(self, x: Array, y: Array) -> Array:
        penalised = x.T @ x + self.alpha * np.eye(x.shape[1])
        return np.asarray(np.linalg.solve(penalised, x.T @ y), dtype=np.float64)
