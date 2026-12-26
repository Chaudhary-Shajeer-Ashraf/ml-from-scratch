"""Learning-rate schedules: functions from the step number to a learning rate."""

import math
from collections.abc import Callable

Schedule = Callable[[int], float]


def _check_initial(initial: float) -> None:
    if initial <= 0:
        raise ValueError(f"initial must be positive, got {initial}")


def step_decay(initial: float, factor: float, every: int) -> Schedule:
    """Multiply the learning rate by factor after every ``every`` steps."""
    _check_initial(initial)
    if not 0 < factor <= 1:
        raise ValueError(f"factor must be above 0 and at most 1, got {factor}")
    if every < 1:
        raise ValueError(f"every must be at least 1, got {every}")
    return lambda step: float(initial * factor ** (step // every))


def cosine_decay(initial: float, total_steps: int) -> Schedule:
    """Lower the learning rate from initial to zero along half a cosine wave."""
    _check_initial(initial)
    if total_steps < 1:
        raise ValueError(f"total_steps must be at least 1, got {total_steps}")

    def schedule(step: int) -> float:
        progress = min(step / total_steps, 1.0)
        return initial * (1 + math.cos(math.pi * progress)) / 2

    return schedule
