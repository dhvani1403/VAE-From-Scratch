"""Loss terms: closed forms, stability, and the KL formula against Monte Carlo."""

import numpy as np
import pytest

from npvae import gradcheck as gc
from npvae.losses import bce_with_logits, gaussian_kl, softmax_cross_entropy


def test_bce_matches_naive_formula():
    rng = np.random.default_rng(0)
    logits = rng.standard_normal((4, 10)) * 3
    x = (rng.random((4, 10)) < 0.5).astype(float)
    p = 1 / (1 + np.exp(-logits))
    naive = -(x * np.log(p) + (1 - x) * np.log(1 - p)).sum(axis=1)
    np.testing.assert_allclose(bce_with_logits(logits, x), naive, rtol=1e-12)


def test_bce_is_finite_for_extreme_logits():
    logits = np.array([[-800.0, 800.0, -800.0, 800.0]])
    x = np.array([[0.0, 1.0, 1.0, 0.0]])
    out = bce_with_logits(logits, x)
    assert np.isfinite(out).all()
    assert out[0] == pytest.approx(1600.0)   # two confident mistakes, 800 nats each


def test_kl_is_zero_at_the_prior():
    assert gaussian_kl(np.zeros((3, 5)), np.zeros((3, 5))) == pytest.approx(np.zeros(3))


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_kl_matches_monte_carlo(seed):
    """KL(q || p) = E_q[log q(z) - log p(z)], estimated with 400k samples per example."""
    rng = np.random.default_rng(seed)
    mu = rng.standard_normal((3, 4))
    logvar = rng.standard_normal((3, 4))
    closed = gaussian_kl(mu, logvar)
    n = 400_000
    sigma = np.exp(0.5 * logvar)
    for i in range(3):
        z = mu[i] + sigma[i] * rng.standard_normal((n, 4))
        log_q = -0.5 * (((z - mu[i]) / sigma[i]) ** 2 + logvar[i] + np.log(2 * np.pi)).sum(axis=1)
        log_p = -0.5 * (z ** 2 + np.log(2 * np.pi)).sum(axis=1)
        diff = log_q - log_p
        est, se = diff.mean(), diff.std(ddof=1) / np.sqrt(n)
        assert abs(est - closed[i]) < 4 * se


def test_softmax_cross_entropy_uniform_logits():
    loss, grad = softmax_cross_entropy(np.zeros((2, 10)), np.array([3, 7]))
    assert loss == pytest.approx(np.log(10))
    np.testing.assert_allclose(grad.sum(axis=1), 0, atol=1e-15)


@pytest.mark.parametrize("row", gc.check_loss_terms(seed=1), ids=lambda r: f"{r['check']}-{r['tensor']}")
def test_loss_gradients(row):
    assert row["rel_error"] < 1e-7


def test_classifier_gradients():
    assert max(r["rel_error"] for r in gc.check_mlp_classifier()) < 1e-7
