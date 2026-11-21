"""The hand-derived VAE gradients and my Adam match PyTorch autograd and torch.optim.Adam."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from npvae.optim import Adam  # noqa: E402
from npvae.torch_reference import TorchVAE  # noqa: E402
from npvae.vae import VAE  # noqa: E402


def make(seed=0, d_in=50, hidden=(32, 16), d=4, n=16):
    rng = np.random.default_rng(seed)
    model = VAE(d_in, list(hidden), d, rng, np.float64)
    x = (rng.random((n, d_in)) < 0.4).astype(np.float64)
    return model, TorchVAE.from_numpy(model, torch.float64), x, rng


def test_same_loss_and_gradients_at_init():
    model, tmodel, x, rng = make()
    eps = rng.standard_normal((x.shape[0], 4))
    out = model.loss_and_grads(x, eps, beta=1.5)
    loss_t = tmodel(torch.from_numpy(x), torch.from_numpy(eps), beta=1.5)[0]
    loss_t.backward()
    assert out["loss"] == pytest.approx(float(loss_t.detach()), abs=1e-12)
    for a, b in zip(model.gradients(), tmodel.numpy_grads()):
        np.testing.assert_allclose(a, b, rtol=1e-10, atol=1e-13)


def test_training_in_lockstep():
    model, tmodel, x_all, rng = make(seed=1, n=200)
    opt = Adam(model.parameters(), lr=1e-2)
    t_opt = torch.optim.Adam(tmodel.parameters(), lr=1e-2)
    for step in range(50):
        idx = rng.choice(200, 32, replace=False)
        eps = rng.standard_normal((32, 4))
        out = model.loss_and_grads(x_all[idx], eps)
        t_opt.zero_grad()
        loss_t = tmodel(torch.from_numpy(x_all[idx]), torch.from_numpy(eps))[0]
        loss_t.backward()
        assert out["loss"] == pytest.approx(float(loss_t.detach()), abs=1e-9)
        opt.step(model.gradients())
        t_opt.step()
    for a, b in zip(model.parameters(), tmodel.numpy_params()):
        np.testing.assert_allclose(a, b, atol=1e-10)
