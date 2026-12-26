"""Learning-rate schedules: functions from the step number to a learning rate."""

import math
from collections.abc import Callable

Schedule = Callable[[int], float]


def step_decay(initial: float, factor: float, every: int) -> Schedule:
    """Multiply the learning rate by factor after every ``every`` steps."""
    return lambda step: float(initial * factor ** (step // every))


def cosine_decay(initial: float, total_steps: int) -> Schedule:
    """Lower the learning rate from initial to zero along half a cosine wave."""

    def schedule(step: int) -> float:
        progress = min(step / total_steps, 1.0)
        return initial * (1 + math.cos(math.pi * progress)) / 2

    return schedule
