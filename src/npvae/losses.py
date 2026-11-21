"""Loss terms and their gradients, all derived by hand (README section 3 and 4).

Conventions: per-example losses are returned as arrays of shape (N,). The
training objective is their batch mean, so the gradient helpers return
gradients of the *per-example* loss and the caller divides by N.
"""

from typing import Tuple

import numpy as np

from .layers import sigmoid


def bce_with_logits(logits: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Bernoulli negative log-likelihood, summed over pixels, per example.

    For one pixel with logit l and target x in {0, 1}:
        -log p(x | l) = -x log s(l) - (1 - x) log(1 - s(l))
                      = max(l, 0) - l x + log(1 + exp(-|l|)).
    The second form never takes the log of 0 or exponentiates a large number.
    """
    per_pixel = np.maximum(logits, 0) - logits * x + np.log1p(np.exp(-np.abs(logits)))
    return per_pixel.sum(axis=1)


def bce_with_logits_grad(logits: np.ndarray, x: np.ndarray) -> np.ndarray:
    """d/dl of the per-pixel BCE: s(l) - x."""
    return sigmoid(logits) - x


def gaussian_kl(mu: np.ndarray, logvar: np.ndarray) -> np.ndarray:
    """KL( N(mu, diag(exp(logvar))) || N(0, I) ) per example:
        0.5 * sum_k (mu_k^2 + exp(logvar_k) - 1 - logvar_k).
    """
    return 0.5 * np.sum(mu ** 2 + np.exp(logvar) - 1.0 - logvar, axis=1)


def gaussian_kl_grads(mu: np.ndarray, logvar: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Gradients of the per-example KL: dKL/dmu = mu, dKL/dlogvar = 0.5 (exp(logvar) - 1)."""
    return mu, 0.5 * (np.exp(logvar) - 1.0)


def softmax_cross_entropy(logits: np.ndarray, y: np.ndarray) -> Tuple[float, np.ndarray]:
    """Mean cross-entropy over the batch and its gradient w.r.t. the logits.

    With p = softmax(l), the loss for one example with label y is -log p_y and
    dL/dl = p - onehot(y). Dividing by N gives the gradient of the batch mean.
    """
    n = logits.shape[0]
    shifted = logits - logits.max(axis=1, keepdims=True)
    log_z = np.log(np.exp(shifted).sum(axis=1, keepdims=True))
    log_p = shifted - log_z
    loss = float(-log_p[np.arange(n), y].mean())
    grad = np.exp(log_p)
    grad[np.arange(n), y] -= 1.0
    return loss, grad / n
