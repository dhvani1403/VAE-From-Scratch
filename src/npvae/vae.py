"""The variational autoencoder with a hand-derived backward pass.

Model (README section 4):

    encoder:  x  ->  h = MLP(x)  ->  [mu, logvar]          (2 * d_latent outputs)
    sample:   z = mu + sigma * eps,  sigma = exp(logvar / 2),  eps ~ N(0, I)
    decoder:  z  ->  logits = MLP(z)  (+ x (W * M) for the optional strong decoder)
    p(x | z) = prod_j Bernoulli(x_j ; sigmoid(logits_j))

Per-example loss (negative ELBO, with a weight beta on the KL term):

    L(x) = BCE(logits, x) + beta * KL( N(mu, sigma^2) || N(0, I) )

The training objective is the batch mean of L. ``eps`` is passed in from
outside so that gradient checks and the PyTorch comparison can hold it fixed.
"""

from typing import Dict, List, Optional

import numpy as np

from .layers import MaskedDense, Sequential, mlp, sigmoid
from .losses import bce_with_logits, bce_with_logits_grad, gaussian_kl, gaussian_kl_grads


class VAE:
    """VAE with MLP encoder and decoder.

    Parameters
    ----------
    d_in : number of pixels (784 for MNIST).
    hidden : hidden layer widths of the encoder, e.g. [512, 256]. The decoder
        mirrors them in reverse order.
    d_latent : latent dimension d.
    rng : NumPy generator used for weight initialisation.
    dtype : np.float32 for training, np.float64 for gradient checks.
    autoregressive : if True, add a masked linear term from the image to the
        decoder logits, so pixel j can also see pixels 0..j-1. This makes the
        decoder strong enough to model much of the data without using z.
    """

    def __init__(self, d_in: int, hidden: List[int], d_latent: int, rng: np.random.Generator,
                 dtype: type = np.float32, autoregressive: bool = False) -> None:
        self.d_in, self.hidden, self.d_latent = d_in, list(hidden), d_latent
        self.dtype = dtype
        self.encoder = mlp([d_in] + list(hidden) + [2 * d_latent], rng, dtype)
        self.decoder = mlp([d_latent] + list(reversed(hidden)) + [d_in], rng, dtype)
        self.ar: Optional[MaskedDense] = None
        if autoregressive:
            self.ar = MaskedDense(MaskedDense.autoregressive_mask(d_in), dtype)
        self._cache: Dict[str, np.ndarray] = {}

    # ----------------------------------------------------------------- params
    def modules(self) -> List[object]:
        mods: List[object] = [self.encoder, self.decoder]
        if self.ar is not None:
            mods.append(self.ar)
        return mods

    def parameters(self) -> List[np.ndarray]:
        return [p for m in self.modules() for p in m.parameters()]  # type: ignore[attr-defined]

    def gradients(self) -> List[np.ndarray]:
        return [g for m in self.modules() for g in m.gradients()]  # type: ignore[attr-defined]

    def n_parameters(self) -> int:
        return int(sum(p.size for p in self.parameters()))

    def state_dict(self) -> Dict[str, np.ndarray]:
        return {f"p{i}": p for i, p in enumerate(self.parameters())}

    def load_state_dict(self, state: Dict[str, np.ndarray]) -> None:
        for i, p in enumerate(self.parameters()):
            p[...] = state[f"p{i}"]

    # ---------------------------------------------------------------- forward
    def encode(self, x: np.ndarray):
        """Return (mu, logvar), each of shape (N, d_latent)."""
        out = self.encoder.forward(x)
        return out[:, :self.d_latent], out[:, self.d_latent:]

    def decode_logits(self, z: np.ndarray, x: Optional[np.ndarray] = None) -> np.ndarray:
        """Decoder logits. The strong decoder also needs the image x (teacher forcing)."""
        logits = self.decoder.forward(z)
        if self.ar is not None:
            assert x is not None, "the autoregressive decoder needs x"
            logits = logits + self.ar.forward(x)
        return logits

    def decode_probs(self, z: np.ndarray) -> np.ndarray:
        """Bernoulli means sigmoid(logits) for the plain decoder (used for pictures)."""
        assert self.ar is None, "use sample_autoregressive for the strong decoder"
        return sigmoid(self.decoder.forward(z))

    def forward(self, x: np.ndarray, eps: np.ndarray, beta: float = 1.0) -> Dict[str, float]:
        """Compute the batch-mean loss and cache everything the backward pass needs."""
        mu, logvar = self.encode(x)
        sigma = np.exp(0.5 * logvar)
        z = mu + sigma * eps
        logits = self.decode_logits(z, x)
        recon = bce_with_logits(logits, x)
        kl = gaussian_kl(mu, logvar)
        self._cache = dict(x=x, eps=eps, mu=mu, logvar=logvar, sigma=sigma, logits=logits)
        self._beta = beta
        return {"loss": float(np.mean(recon + beta * kl)), "recon": float(recon.mean()),
                "kl": float(kl.mean())}

    # --------------------------------------------------------------- backward
    def backward(self) -> None:
        """Hand-derived gradients of the batch-mean loss w.r.t. every parameter.

        With n the batch size and G_z = dL/dz from the decoder:
            dL/dlogits = (sigmoid(logits) - x) / n
            dL/dmu     = G_z + beta * mu / n
            dL/dlogvar = G_z * eps * sigma / 2 + beta * (exp(logvar) - 1) / (2 n)
        The term G_z * eps * sigma / 2 is the path through the reparameterisation,
        because dz/dlogvar = eps * d(sigma)/d(logvar) = eps * sigma / 2.
        """
        c, beta = self._cache, self._beta
        n = c["x"].shape[0]
        g_logits = bce_with_logits_grad(c["logits"], c["x"]) / n
        if self.ar is not None:
            self.ar.backward(g_logits)          # parameter gradient only; x is data
        g_z = self.decoder.backward(g_logits)
        kl_mu, kl_logvar = gaussian_kl_grads(c["mu"], c["logvar"])
        g_mu = g_z + beta * kl_mu / n
        g_logvar = g_z * c["eps"] * c["sigma"] * 0.5 + beta * kl_logvar / n
        self.encoder.backward(np.concatenate([g_mu, g_logvar], axis=1))

    def loss_and_grads(self, x: np.ndarray, eps: np.ndarray, beta: float = 1.0) -> Dict[str, float]:
        out = self.forward(x, eps, beta)
        self.backward()
        return out

    # ------------------------------------------------------------- evaluation
    def negative_elbo(self, x: np.ndarray, rng: np.random.Generator, n_samples: int = 10,
                      batch_size: int = 1000) -> Dict[str, np.ndarray]:
        """Per-example negative ELBO (beta = 1) in nats, averaged over n_samples draws of eps.

        Returns arrays of shape (N,) for 'nelbo', 'recon' and 'kl', plus 'mu' (N, d).
        The KL term is exact; only the reconstruction term is a Monte Carlo average.
        """
        recon_all, kl_all, mu_all = [], [], []
        for start in range(0, x.shape[0], batch_size):
            xb = x[start:start + batch_size]
            mu, logvar = self.encode(xb)
            sigma = np.exp(0.5 * logvar)
            rec = np.zeros(xb.shape[0])
            for _ in range(n_samples):
                eps = rng.standard_normal(mu.shape).astype(self.dtype)
                rec += bce_with_logits(self.decode_logits(mu + sigma * eps, xb), xb)
            recon_all.append(rec / n_samples)
            kl_all.append(gaussian_kl(mu, logvar).astype(np.float64))
            mu_all.append(mu)
        recon, kl = np.concatenate(recon_all), np.concatenate(kl_all)
        return {"nelbo": recon + kl, "recon": recon, "kl": kl, "mu": np.concatenate(mu_all)}
