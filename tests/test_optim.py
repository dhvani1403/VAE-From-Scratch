"""Adam: bias correction and convergence on a quadratic."""

import numpy as np
import pytest

from npvae.optim import Adam


def quadratic(theta, A, c):
    r = theta - c
    return 0.5 * r @ A @ r, A @ r


def test_first_step_has_size_lr():
    """With bias correction, m_hat = g and v_hat = g^2 at t = 1, so every
    coordinate moves by lr * g / (|g| + eps), i.e. almost exactly lr."""
    theta = np.array([1.0, -2.0, 3.0])
    g = np.array([0.001, -5.0, 300.0])
    opt = Adam([theta], lr=0.01)
    before = theta.copy()
    opt.step([g])
    np.testing.assert_allclose(before - theta, 0.01 * g / (np.abs(g) + 1e-8), rtol=1e-12)


def test_matches_hand_computed_second_step():
    theta = np.array([0.5])
    opt = Adam([theta], lr=0.1, beta1=0.9, beta2=0.999, eps=1e-8)
    opt.step([np.array([2.0])])
    opt.step([np.array([-1.0])])
    m = 0.9 * (0.1 * 2.0) + 0.1 * (-1.0)
    v = 0.999 * (0.001 * 4.0) + 0.001 * 1.0
    step2 = 0.1 * (m / (1 - 0.9 ** 2)) / (np.sqrt(v / (1 - 0.999 ** 2)) + 1e-8)
    step1 = 0.1 * 2.0 / (2.0 + 1e-8)        # first step: lr * g / (|g| + eps)
    expected = 0.5 - step1 - step2
    assert theta[0] == pytest.approx(expected, rel=1e-12)


def test_converges_on_ill_conditioned_quadratic():
    rng = np.random.default_rng(0)
    Q, _ = np.linalg.qr(rng.standard_normal((5, 5)))
    A = Q @ np.diag([100.0, 10.0, 1.0, 0.1, 0.01]) @ Q.T
    c = rng.standard_normal(5)
    theta = np.zeros(5)
    opt = Adam([theta], lr=0.05)
    f0 = quadratic(theta, A, c)[0]
    for t in range(20_000):
        opt.lr = 0.05 / np.sqrt(1 + t / 100)     # decaying step so Adam settles
        opt.step([quadratic(theta, A, c)[1]])
    assert quadratic(theta, A, c)[0] < 1e-6 * f0
    np.testing.assert_allclose(theta, c, atol=2e-3)


def test_matches_torch_adam_on_quadratic():
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(1)
    A = np.diag([3.0, 0.5, 0.1])
    c = rng.standard_normal(3)
    theta = np.zeros(3)
    t_theta = torch.zeros(3, dtype=torch.float64, requires_grad=True)
    opt = Adam([theta], lr=0.01)
    t_opt = torch.optim.Adam([t_theta], lr=0.01)
    At, ct = torch.from_numpy(A), torch.from_numpy(c)
    for _ in range(500):
        opt.step([quadratic(theta, A, c)[1]])
        t_opt.zero_grad()
        loss = 0.5 * (t_theta - ct) @ At @ (t_theta - ct)
        loss.backward()
        t_opt.step()
    np.testing.assert_allclose(theta, t_theta.detach().numpy(), atol=1e-12)
