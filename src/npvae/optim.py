"""Adam (Kingma and Ba, 2015) with bias correction, written from scratch."""

from typing import List

import numpy as np


class Adam:
    """Adam optimiser.

    For each parameter theta with gradient g at step t = 1, 2, ...:
        m_t     = beta1 m_{t-1} + (1 - beta1) g
        v_t     = beta2 v_{t-1} + (1 - beta2) g^2
        m_hat   = m_t / (1 - beta1^t)
        v_hat   = v_t / (1 - beta2^t)
        theta  -= lr * m_hat / (sqrt(v_hat) + eps)

    Parameters are updated in place, so the arrays held by the layers change.
    """

    def __init__(self, params: List[np.ndarray], lr: float = 1e-3, beta1: float = 0.9,
                 beta2: float = 0.999, eps: float = 1e-8) -> None:
        self.params = params
        self.lr, self.beta1, self.beta2, self.eps = lr, beta1, beta2, eps
        self.m = [np.zeros_like(p) for p in params]
        self.v = [np.zeros_like(p) for p in params]
        self.t = 0

    def step(self, grads: List[np.ndarray]) -> None:
        """Apply one update using the given gradients (same order as ``params``)."""
        assert len(grads) == len(self.params)
        self.t += 1
        bc1 = 1.0 - self.beta1 ** self.t
        bc2 = 1.0 - self.beta2 ** self.t
        for p, g, m, v in zip(self.params, grads, self.m, self.v):
            m *= self.beta1
            m += (1.0 - self.beta1) * g
            v *= self.beta2
            v += (1.0 - self.beta2) * (g * g)
            m_hat = m / bc1
            v_hat = v / bc2
            p -= (self.lr * m_hat / (np.sqrt(v_hat) + self.eps)).astype(p.dtype)
