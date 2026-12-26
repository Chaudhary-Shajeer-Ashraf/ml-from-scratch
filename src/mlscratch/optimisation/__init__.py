"""Optimisers, learning-rate schedules and mini-batches (milestone M3)."""

from mlscratch.optimisation.batches import minibatches
from mlscratch.optimisation.optimisers import (
    SGD,
    Adam,
    Momentum,
    Optimiser,
    RMSProp,
    optimise,
)
from mlscratch.optimisation.schedules import Schedule, cosine_decay, step_decay

__all__ = [
    "SGD",
    "Adam",
    "Momentum",
    "Optimiser",
    "RMSProp",
    "Schedule",
    "cosine_decay",
    "minibatches",
    "optimise",
    "step_decay",
]
