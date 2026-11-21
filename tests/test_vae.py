"""VAE shapes, reparameterisation, full-loss gradient checks and evaluation."""

import numpy as np
import pytest

from npvae import gradcheck as gc
from npvae.metrics import active_units
from npvae.vae import VAE

TOL = 1e-7


def test_shapes():
    rng = np.random.default_rng(0)
    model = VAE(784, [64], 5, rng)
    x = (rng.random((7, 784)) < 0.3).astype(np.float32)
    mu, logvar = model.encode(x)
    assert mu.shape == (7, 5) and logvar.shape == (7, 5)
    assert model.decode_probs(mu).shape == (7, 784)
    out = model.loss_and_grads(x, rng.standard_normal((7, 5)).astype(np.float32))
    assert set(out) == {"loss", "recon", "kl"} and np.isfinite(out["loss"])
    assert all(p.shape == g.shape for p, g in zip(model.parameters(), model.gradients()))
    assert model.n_parameters() == 784 * 64 + 64 + 64 * 10 + 10 + 5 * 64 + 64 + 64 * 784 + 784


def test_loss_is_recon_plus_beta_kl():
    model, x, eps = gc.small_vae_problem(0)
    out = model.forward(x, eps, beta=3.0)
    assert out["loss"] == pytest.approx(out["recon"] + 3.0 * out["kl"])


def test_zero_noise_decodes_the_mean():
    model, x, _ = gc.small_vae_problem(0)
    mu, _ = model.encode(x)
    model.forward(x, np.zeros((x.shape[0], 3)))
    np.testing.assert_allclose(model.decode_logits(mu), model._cache["logits"])


@pytest.mark.parametrize("seed", [5, 11, 12])
def test_full_vae_gradients(seed):
    model, x, eps = gc.small_vae_problem(seed)
    assert max(r["rel_error"] for r in gc.check_vae("vae", model, x, eps)) < TOL


@pytest.mark.parametrize("beta", [0.5, 4.0])
def test_full_vae_gradients_strong_decoder(beta):
    model, x, eps = gc.small_vae_problem(6, autoregressive=True)
    rows = gc.check_vae("VAE (strong decoder)", model, x, eps, beta=beta)
    assert max(r["rel_error"] for r in rows) < TOL


def test_masked_weights_stay_zero_under_training():
    """Adam never moves entries the mask removes, because their gradient is exactly 0."""
    from npvae.optim import Adam
    model, x, eps = gc.small_vae_problem(6, autoregressive=True)
    opt = Adam(model.parameters(), lr=0.01)
    for _ in range(5):
        model.loss_and_grads(x, eps)
        opt.step(model.gradients())
    W, M = model.ar.params["W"], model.ar.mask
    assert np.all(W[M == 0] == 0)


def test_negative_elbo_single_sample_matches_forward():
    model, x, _ = gc.small_vae_problem(0)
    rng_a, rng_b = np.random.default_rng(9), np.random.default_rng(9)
    ev = model.negative_elbo(x, rng_a, n_samples=1)
    eps = rng_b.standard_normal((x.shape[0], 3))
    out = model.forward(x, eps)
    assert ev["nelbo"].mean() == pytest.approx(out["loss"], rel=1e-12)


def test_active_units():
    rng = np.random.default_rng(0)
    mu = np.concatenate([rng.standard_normal((1000, 3)),          # informative
                         0.01 * rng.standard_normal((1000, 2))], 1)  # nearly constant
    assert active_units(mu) == 3


def test_training_is_deterministic():
    """Two runs with the same seeds give bit-identical parameters."""
    from npvae.optim import Adam

    def train():
        rng = np.random.default_rng(0)
        model = VAE(30, [16], 3, np.random.default_rng(1))
        x = (rng.random((64, 30)) < 0.4).astype(np.float32)
        opt = Adam(model.parameters())
        for _ in range(20):
            model.loss_and_grads(x, rng.standard_normal((64, 3)).astype(np.float32))
            opt.step(model.gradients())
        return model.parameters()

    for a, b in zip(train(), train()):
        assert np.array_equal(a, b)
