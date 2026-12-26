"""First-order optimisers.

The derivations are in ``docs/derivations/optimisers.md``.
"""

from abc import ABC, abstractmethod
from collections.abc import Callable

import numpy as np

from mlscratch._validation import Array
from mlscratch.optimisation.schedules import Schedule


def _check_decay(name: str, value: float) -> float:
    if not 0 <= value < 1:
        raise ValueError(f"{name} must be at least 0 and below 1, got {value}")
    return value


class Optimiser(ABC):
    """Updates weights from gradients.

    An optimiser remembers earlier gradients, so create a new one for each training run.

    Args:
        learning_rate: A positive number, or a schedule that maps the step number
            (starting at 0) to a learning rate.
    """

    def __init__(self, learning_rate: float | Schedule) -> None:
        """Store the settings; see the class docstring."""
        if not callable(learning_rate) and learning_rate <= 0:
            raise ValueError(f"learning_rate must be positive, got {learning_rate}")
        self.learning_rate = learning_rate
        self.steps_taken = 0

    def step(self, w: Array, gradient: Array) -> Array:
        """Return the updated weights. The input weights are not changed."""
        rate = self.learning_rate
        if callable(rate):
            rate = rate(self.steps_taken)
        self.steps_taken += 1
        return w - rate * self._direction(gradient)

    @abstractmethod
    def _direction(self, gradient: Array) -> Array:
        """Return the direction that is multiplied by the learning rate."""


class SGD(Optimiser):
    """Plain gradient descent. It is stochastic when given mini-batch gradients."""

    def _direction(self, gradient: Array) -> Array:
        return gradient


class Momentum(Optimiser):
    """Gradient descent with a velocity that accumulates earlier gradients.

    Args:
        learning_rate: See ``Optimiser``.
        beta: Share of the velocity that is kept at each step.
    """

    def __init__(self, learning_rate: float | Schedule, beta: float = 0.9) -> None:
        """Store the settings; see the class docstring."""
        super().__init__(learning_rate)
        self.beta = _check_decay("beta", beta)
        self._velocity: Array = np.zeros(())

    def _direction(self, gradient: Array) -> Array:
        self._velocity = self.beta * self._velocity + gradient
        return self._velocity


class RMSProp(Optimiser):
    """Divides each gradient by the recent size of that gradient.

    Args:
        learning_rate: See ``Optimiser``.
        beta: Decay rate of the running average of squared gradients.
        epsilon: Small number that prevents division by zero.
    """

    def __init__(
        self,
        learning_rate: float | Schedule,
        beta: float = 0.9,
        epsilon: float = 1e-8,
    ) -> None:
        """Store the settings; see the class docstring."""
        super().__init__(learning_rate)
        self.beta = _check_decay("beta", beta)
        self.epsilon = epsilon
        self._mean_square: Array = np.zeros(())

    def _direction(self, gradient: Array) -> Array:
        self._mean_square = self.beta * self._mean_square + (1 - self.beta) * (
            gradient**2
        )
        direction: Array = gradient / (np.sqrt(self._mean_square) + self.epsilon)
        return direction


class Adam(Optimiser):
    """Combines momentum with RMSProp, and corrects the bias of both averages.

    Args:
        learning_rate: See ``Optimiser``.
        beta1: Decay rate of the running average of gradients.
        beta2: Decay rate of the running average of squared gradients.
        epsilon: Small number that prevents division by zero.
    """

    def __init__(
        self,
        learning_rate: float | Schedule,
        beta1: float = 0.9,
        beta2: float = 0.999,
        epsilon: float = 1e-8,
    ) -> None:
        """Store the settings; see the class docstring."""
        super().__init__(learning_rate)
        self.beta1 = _check_decay("beta1", beta1)
        self.beta2 = _check_decay("beta2", beta2)
        self.epsilon = epsilon
        self._mean: Array = np.zeros(())
        self._mean_square: Array = np.zeros(())

    def _direction(self, gradient: Array) -> Array:
        self._mean = self.beta1 * self._mean + (1 - self.beta1) * gradient
        self._mean_square = self.beta2 * self._mean_square + (1 - self.beta2) * (
            gradient**2
        )
        # Both averages start at zero, so early values are too small without this.
        mean = self._mean / (1 - self.beta1**self.steps_taken)
        mean_square = self._mean_square / (1 - self.beta2**self.steps_taken)
        direction: Array = mean / (np.sqrt(mean_square) + self.epsilon)
        return direction


def optimise(
    gradient: Callable[[Array], Array], start: Array, optimiser: Optimiser, steps: int
) -> Array:
    """Take a fixed number of steps and return every point visited, start included."""
    path = [start]
    for _ in range(steps):
        path.append(optimiser.step(path[-1], gradient(path[-1])))
    return np.array(path)
