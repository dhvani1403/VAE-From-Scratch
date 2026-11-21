"""Central-difference gradient checking (README section 7).

For a scalar function f of a parameter array theta, the numerical gradient of
entry i is

    (f(theta + h e_i) - f(theta - h e_i)) / (2h),

which has truncation error O(h^2). All checks run in float64. The error
measure for one parameter tensor is

    rel_err = ||g_analytic - g_numeric||_2 / max(||g_analytic||_2, ||g_numeric||_2).

To test a layer on its own I use the scalar f = sum(R * layer(x)) with a fixed
random matrix R, so that dL/d(output) = R is a dense, generic upstream gradient.
"""

from typing import Callable, Dict, List, Optional

import numpy as np

from .layers import Dense, Layer, MaskedDense, ReLU, Sigmoid, mlp
from .losses import (bce_with_logits, bce_with_logits_grad, gaussian_kl, gaussian_kl_grads,
                     softmax_cross_entropy)
from .vae import VAE

F64 = np.float64


def numerical_gradient(f: Callable[[], float], theta: np.ndarray, h: float = 1e-5,
                       indices: Optional[np.ndarray] = None) -> np.ndarray:
    """Central differences of f() w.r.t. theta, perturbing theta in place.

    If ``indices`` (flat positions) is given, only those entries are computed and
    the result has the same length as ``indices``.
    """
    flat = theta.reshape(-1)
    idx = np.arange(flat.size) if indices is None else indices
    out = np.empty(len(idx))
    for k, i in enumerate(idx):
        old = flat[i]
        flat[i] = old + h
        f_plus = f()
        flat[i] = old - h
        f_minus = f()
        flat[i] = old
        out[k] = (f_plus - f_minus) / (2 * h)
    return out if indices is not None else out.reshape(theta.shape)


def relative_error(analytic: np.ndarray, numeric: np.ndarray) -> float:
    a, n = analytic.ravel(), numeric.ravel()
    denom = max(np.linalg.norm(a), np.linalg.norm(n), 1e-300)
    return float(np.linalg.norm(a - n) / denom)


def _row(check: str, tensor: str, analytic: np.ndarray, numeric: np.ndarray) -> Dict:
    return {"check": check, "tensor": tensor, "n_entries": int(numeric.size),
            "rel_error": relative_error(analytic, numeric),
            "max_abs_error": float(np.max(np.abs(analytic.ravel() - numeric.ravel())))}


def check_layer(name: str, layer: Layer, x: np.ndarray, rng: np.random.Generator,
                h: float = 1e-5) -> List[Dict]:
    """Check d/d(input) and d/d(every parameter) of sum(R * layer(x))."""
    R = rng.standard_normal(layer.forward(x).shape)

    def f() -> float:
        return float(np.sum(R * layer.forward(x)))

    layer.forward(x)
    gx = layer.backward(R)
    rows = [_row(name, "input", gx, numerical_gradient(f, x, h))]
    for key in sorted(layer.params):
        layer.forward(x)
        layer.backward(R)
        rows.append(_row(name, key, layer.grads[key].copy(),
                         numerical_gradient(f, layer.params[key], h)))
    return rows


def check_all_layers(seed: int = 0) -> List[Dict]:
    """Every layer type, in float64, on small random inputs."""
    rng = np.random.default_rng(seed)
    n, d_in, d_out = 6, 7, 5
    rows: List[Dict] = []
    rows += check_layer("Dense", Dense(d_in, d_out, rng, F64), rng.standard_normal((n, d_in)), rng)
    masked = MaskedDense(MaskedDense.autoregressive_mask(d_in), F64)
    masked.params["W"][...] = rng.standard_normal((d_in, d_in))   # non-zero for the check
    rows += check_layer("MaskedDense", masked, rng.standard_normal((n, d_in)), rng)
    # Keep ReLU inputs away from the kink at 0, where the derivative does not exist.
    x_relu = rng.standard_normal((n, d_in))
    x_relu[np.abs(x_relu) < 1e-3] = 0.5
    rows += check_layer("ReLU", ReLU(), x_relu, rng)
    rows += check_layer("Sigmoid", Sigmoid(), 3 * rng.standard_normal((n, d_in)), rng)
    return rows


def check_loss_terms(seed: int = 1, h: float = 1e-5) -> List[Dict]:
    """BCE-with-logits, softmax cross-entropy, Gaussian KL and the reparameterisation."""
    rng = np.random.default_rng(seed)
    n, d, k = 6, 9, 4
    rows: List[Dict] = []

    logits = 3 * rng.standard_normal((n, d))
    x = (rng.random((n, d)) < 0.5).astype(F64)
    f_bce = lambda: float(bce_with_logits(logits, x).sum())  # noqa: E731
    rows.append(_row("BCE with logits", "logits", bce_with_logits_grad(logits, x),
                     numerical_gradient(f_bce, logits, h)))

    lg = rng.standard_normal((n, 10))
    y = rng.integers(0, 10, size=n)
    _, g = softmax_cross_entropy(lg, y)
    rows.append(_row("Softmax cross-entropy", "logits", g,
                     numerical_gradient(lambda: softmax_cross_entropy(lg, y)[0], lg, h)))

    mu, logvar = rng.standard_normal((n, k)), rng.standard_normal((n, k))
    g_mu, g_lv = gaussian_kl_grads(mu, logvar)
    f_kl = lambda: float(gaussian_kl(mu, logvar).sum())  # noqa: E731
    rows.append(_row("Gaussian KL", "mu", g_mu, numerical_gradient(f_kl, mu, h)))
    rows.append(_row("Gaussian KL", "logvar", g_lv, numerical_gradient(f_kl, logvar, h)))

    eps, R = rng.standard_normal((n, k)), rng.standard_normal((n, k))
    f_z = lambda: float(np.sum(R * (mu + np.exp(0.5 * logvar) * eps)))  # noqa: E731
    rows.append(_row("Reparameterisation z = mu + sigma*eps", "mu", R,
                     numerical_gradient(f_z, mu, h)))
    rows.append(_row("Reparameterisation z = mu + sigma*eps", "logvar",
                     R * eps * 0.5 * np.exp(0.5 * logvar), numerical_gradient(f_z, logvar, h)))
    return rows


def _tensor_names(model: VAE) -> List[str]:
    names = []
    for part, seq in (("enc", model.encoder), ("dec", model.decoder)):
        dense_i = 0
        for layer in seq.layers:
            if layer.params:
                names += [f"{part}{dense_i}.{k}" for k in sorted(layer.params)]
                dense_i += 1
    if model.ar is not None:
        names.append("ar.W")
    return names


def check_vae(name: str, model: VAE, x: np.ndarray, eps: np.ndarray, beta: float = 1.0,
              h: float = 1e-5, max_entries: Optional[int] = None,
              rng: Optional[np.random.Generator] = None) -> List[Dict]:
    """Full VAE loss (batch mean) with eps held fixed, w.r.t. every parameter tensor.

    If ``max_entries`` is set, a random subset of that many entries per tensor is
    checked (used for the full-size network, where checking all 600k+ entries
    one by one would take too long).
    """
    model.loss_and_grads(x, eps, beta)
    analytic = [g.copy() for g in model.gradients()]
    f = lambda: model.forward(x, eps, beta)["loss"]  # noqa: E731
    rows = []
    for tname, p, ga in zip(_tensor_names(model), model.parameters(), analytic):
        if name.endswith("(strong decoder)") and tname == "ar.W":
            # Only entries above the diagonal are real parameters.
            allowed = np.flatnonzero(model.ar.mask.ravel())  # type: ignore[union-attr]
        else:
            allowed = np.arange(p.size)
        if max_entries is not None and allowed.size > max_entries:
            assert rng is not None
            idx = np.sort(rng.choice(allowed, size=max_entries, replace=False))
        elif allowed.size < p.size:
            idx = allowed
        else:
            idx = None
        num = numerical_gradient(f, p, h, idx)
        ana = ga.ravel()[idx] if idx is not None else ga
        rows.append(_row(name, tname, ana, num))
    return rows


def check_mlp_classifier(seed: int = 3, h: float = 1e-5) -> List[Dict]:
    """The classifier's mean cross-entropy w.r.t. all its parameters."""
    rng = np.random.default_rng(seed)
    net = mlp([8, 7, 6, 10], rng, F64)
    x, y = rng.standard_normal((5, 8)), rng.integers(0, 10, 5)
    _, g = softmax_cross_entropy(net.forward(x), y)
    net.backward(g)
    analytic = [gr.copy() for gr in net.gradients()]
    f = lambda: softmax_cross_entropy(net.forward(x), y)[0]  # noqa: E731
    names = [f"layer{i}.{k}" for i, l in enumerate([l for l in net.layers if l.params])
             for k in sorted(l.params)]
    return [_row("MLP classifier loss", n, a, numerical_gradient(f, p, h))
            for n, p, a in zip(names, net.parameters(), analytic)]


def small_vae_problem(seed: int, autoregressive: bool = False, d_in: int = 12):
    """A tiny float64 VAE and batch, small enough to check every entry."""
    rng = np.random.default_rng(seed)
    model = VAE(d_in, [10, 8], 3, rng, F64, autoregressive=autoregressive)
    if autoregressive:
        model.ar.params["W"][...] = 0.3 * rng.standard_normal((d_in, d_in)) * model.ar.mask
    x = (rng.random((5, d_in)) < 0.4).astype(F64)
    eps = rng.standard_normal((5, 3))
    return model, x, eps
