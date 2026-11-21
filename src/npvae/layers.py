"""Layers with hand-derived forward and backward passes.

Every layer follows the same contract:

* ``forward(x)`` takes a batch ``x`` of shape (N, d_in), caches what the
  backward pass needs, and returns the output of shape (N, d_out).
* ``backward(g)`` takes ``g = dL/d(output)`` of shape (N, d_out), stores the
  parameter gradients in ``self.grads`` and returns ``dL/d(input)``.

Rows are examples, so a dense layer computes ``Y = X W + b``. The matrix-form
derivations are in the README (section 3).
"""

from typing import Dict, List, Optional

import numpy as np


class Layer:
    """Base class. Layers without parameters leave ``params`` empty."""

    def __init__(self) -> None:
        self.params: Dict[str, np.ndarray] = {}
        self.grads: Dict[str, np.ndarray] = {}

    def forward(self, x: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def backward(self, grad_out: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def parameters(self) -> List[np.ndarray]:
        return [self.params[k] for k in sorted(self.params)]

    def gradients(self) -> List[np.ndarray]:
        return [self.grads[k] for k in sorted(self.params)]


class Dense(Layer):
    """Affine layer ``Y = X W + b`` with W of shape (d_in, d_out).

    Initialisation: W and b are drawn from U(-1/sqrt(d_in), 1/sqrt(d_in)),
    which is what PyTorch's ``nn.Linear`` does by default. Using the same
    scheme makes the independent PyTorch comparison a fair one.

    Backward (derived in the README):
        dL/dW = X^T G,   dL/db = 1^T G,   dL/dX = G W^T.
    """

    def __init__(self, d_in: int, d_out: int, rng: np.random.Generator,
                 dtype: type = np.float32) -> None:
        super().__init__()
        bound = 1.0 / np.sqrt(d_in)
        self.params["W"] = rng.uniform(-bound, bound, size=(d_in, d_out)).astype(dtype)
        self.params["b"] = rng.uniform(-bound, bound, size=(d_out,)).astype(dtype)
        self.grads["W"] = np.zeros_like(self.params["W"])
        self.grads["b"] = np.zeros_like(self.params["b"])
        self._x: Optional[np.ndarray] = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        self._x = x
        return x @ self.params["W"] + self.params["b"]

    def backward(self, grad_out: np.ndarray) -> np.ndarray:
        assert self._x is not None, "forward must be called before backward"
        self.grads["W"] = self._x.T @ grad_out
        self.grads["b"] = grad_out.sum(axis=0)
        return grad_out @ self.params["W"].T


class MaskedDense(Layer):
    """Linear map ``Y = X (W * M)`` with a fixed binary mask M and no bias.

    With ``M[i, j] = 1`` only for ``i < j`` (strictly upper triangular), output j
    depends only on inputs 0..j-1. Applied to the image itself, this gives an
    autoregressive term ``p(x_j | x_<j, z)`` in raster order. I use it to build a
    deliberately strong decoder for the posterior-collapse experiment.

    Backward: dL/dW = (X^T G) * M,  dL/dX = G (W * M)^T.
    W starts at zero, so the model begins as a plain VAE.
    """

    def __init__(self, mask: np.ndarray, dtype: type = np.float32) -> None:
        super().__init__()
        self.mask = mask.astype(dtype)
        self.params["W"] = np.zeros(mask.shape, dtype=dtype)
        self.grads["W"] = np.zeros_like(self.params["W"])
        self._x: Optional[np.ndarray] = None

    @staticmethod
    def autoregressive_mask(d: int) -> np.ndarray:
        """Strictly upper-triangular mask: output j sees inputs i < j."""
        return np.triu(np.ones((d, d)), k=1)

    def forward(self, x: np.ndarray) -> np.ndarray:
        self._x = x
        return x @ (self.params["W"] * self.mask)

    def backward(self, grad_out: np.ndarray) -> np.ndarray:
        assert self._x is not None, "forward must be called before backward"
        self.grads["W"] = (self._x.T @ grad_out) * self.mask
        return grad_out @ (self.params["W"] * self.mask).T


class ReLU(Layer):
    """Elementwise max(0, x). Backward: G * 1[x > 0] (the derivative at 0 is taken as 0)."""

    def __init__(self) -> None:
        super().__init__()
        self._mask: Optional[np.ndarray] = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        self._mask = x > 0
        return x * self._mask

    def backward(self, grad_out: np.ndarray) -> np.ndarray:
        assert self._mask is not None, "forward must be called before backward"
        return grad_out * self._mask


def sigmoid(x: np.ndarray) -> np.ndarray:
    """Numerically stable logistic function 1 / (1 + exp(-x))."""
    out = np.empty_like(x)
    pos = x >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    ex = np.exp(x[~pos])
    out[~pos] = ex / (1.0 + ex)
    return out


class Sigmoid(Layer):
    """Elementwise logistic function. Backward: G * s * (1 - s) with s = sigmoid(x)."""

    def __init__(self) -> None:
        super().__init__()
        self._s: Optional[np.ndarray] = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        self._s = sigmoid(x)
        return self._s

    def backward(self, grad_out: np.ndarray) -> np.ndarray:
        assert self._s is not None, "forward must be called before backward"
        return grad_out * self._s * (1.0 - self._s)


class Sequential(Layer):
    """A chain of layers. Backward runs the chain rule through them in reverse."""

    def __init__(self, layers: List[Layer]) -> None:
        super().__init__()
        self.layers = layers

    def forward(self, x: np.ndarray) -> np.ndarray:
        for layer in self.layers:
            x = layer.forward(x)
        return x

    def backward(self, grad_out: np.ndarray) -> np.ndarray:
        for layer in reversed(self.layers):
            grad_out = layer.backward(grad_out)
        return grad_out

    def parameters(self) -> List[np.ndarray]:
        return [p for layer in self.layers for p in layer.parameters()]

    def gradients(self) -> List[np.ndarray]:
        return [g for layer in self.layers for g in layer.gradients()]


def mlp(sizes: List[int], rng: np.random.Generator, dtype: type = np.float32,
        final_activation: Optional[Layer] = None) -> Sequential:
    """Dense layers with ReLU between them, e.g. sizes=[784, 512, 10]."""
    layers: List[Layer] = []
    for i, (a, b) in enumerate(zip(sizes[:-1], sizes[1:])):
        layers.append(Dense(a, b, rng, dtype))
        if i < len(sizes) - 2:
            layers.append(ReLU())
    if final_activation is not None:
        layers.append(final_activation)
    return Sequential(layers)
