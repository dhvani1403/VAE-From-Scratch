"""Evaluation helpers."""

import numpy as np

ACTIVE_UNIT_THRESHOLD = 0.01


def active_units(mu: np.ndarray, threshold: float = ACTIVE_UNIT_THRESHOLD) -> int:
    """Number of latent units u with Var_x( E[z_u | x] ) > threshold (Burda et al., 2016).

    ``mu`` holds the encoder means E[z | x] for a set of inputs, shape (N, d).
    A unit whose mean barely moves as x changes carries no information about x.
    """
    return int(np.sum(mu.var(axis=0) > threshold))


def per_unit_variance(mu: np.ndarray) -> np.ndarray:
    """Var_x( E[z_u | x] ) for every unit u."""
    return mu.var(axis=0)
