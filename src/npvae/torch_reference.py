"""A PyTorch twin of the NumPy VAE, used only to cross-check it.

``TorchVAE.from_numpy`` copies the NumPy weights over (transposing W, since
``nn.Linear`` stores weights as (d_out, d_in)), so both models start from
exactly the same point. PyTorch's autograd then provides an independent
gradient computation to compare against the hand-derived one.
"""

from typing import List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .layers import Dense
from .vae import VAE


def _mlp(sizes: List[int]) -> nn.Sequential:
    layers: List[nn.Module] = []
    for i, (a, b) in enumerate(zip(sizes[:-1], sizes[1:])):
        layers.append(nn.Linear(a, b))
        if i < len(sizes) - 2:
            layers.append(nn.ReLU())
    return nn.Sequential(*layers)


class TorchVAE(nn.Module):
    """Same architecture and loss as ``npvae.vae.VAE`` (without the strong decoder)."""

    def __init__(self, d_in: int, hidden: List[int], d_latent: int) -> None:
        super().__init__()
        self.d_latent = d_latent
        self.encoder = _mlp([d_in] + list(hidden) + [2 * d_latent])
        self.decoder = _mlp([d_latent] + list(reversed(hidden)) + [d_in])

    def forward(self, x: torch.Tensor, eps: torch.Tensor, beta: float = 1.0):
        out = self.encoder(x)
        mu, logvar = out[:, :self.d_latent], out[:, self.d_latent:]
        z = mu + torch.exp(0.5 * logvar) * eps
        logits = self.decoder(z)
        recon = F.binary_cross_entropy_with_logits(logits, x, reduction="none").sum(dim=1)
        kl = 0.5 * (mu ** 2 + torch.exp(logvar) - 1.0 - logvar).sum(dim=1)
        return (recon + beta * kl).mean(), recon, kl, mu

    def linears(self) -> List[nn.Linear]:
        return [m for m in list(self.encoder) + list(self.decoder) if isinstance(m, nn.Linear)]

    @classmethod
    def from_numpy(cls, model: VAE, dtype: torch.dtype = torch.float64) -> "TorchVAE":
        assert model.ar is None, "the strong decoder is not mirrored in PyTorch"
        tm = cls(model.d_in, model.hidden, model.d_latent).to(dtype)
        np_dense = [l for s in (model.encoder, model.decoder) for l in s.layers if isinstance(l, Dense)]
        with torch.no_grad():
            for lin, dense in zip(tm.linears(), np_dense):
                lin.weight.copy_(torch.from_numpy(dense.params["W"].T.copy()))
                lin.bias.copy_(torch.from_numpy(dense.params["b"].copy()))
        return tm

    def numpy_order(self) -> List[torch.Tensor]:
        """Parameters in the same order as ``VAE.parameters()`` (W then b per layer)."""
        out: List[torch.Tensor] = []
        for lin in self.linears():
            out += [lin.weight, lin.bias]
        return out

    def numpy_params(self) -> List[np.ndarray]:
        """Parameters as NumPy arrays in NumPy layout (W transposed back)."""
        out = []
        for lin in self.linears():
            out += [lin.weight.detach().numpy().T.copy(), lin.bias.detach().numpy().copy()]
        return out

    def numpy_grads(self) -> List[np.ndarray]:
        out = []
        for lin in self.linears():
            out += [lin.weight.grad.numpy().T.copy(), lin.bias.grad.numpy().copy()]
        return out
