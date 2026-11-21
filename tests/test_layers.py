"""Layer shapes, numerical stability and gradient checks for every layer type."""

import numpy as np
import pytest

from npvae import gradcheck as gc
from npvae.layers import Dense, MaskedDense, ReLU, Sigmoid, mlp, sigmoid

TOL = 1e-7


def test_dense_shapes_and_values():
    rng = np.random.default_rng(0)
    layer = Dense(5, 3, rng, np.float64)
    x = rng.standard_normal((4, 5))
    y = layer.forward(x)
    assert y.shape == (4, 3)
    np.testing.assert_allclose(y, x @ layer.params["W"] + layer.params["b"])
    gx = layer.backward(np.ones((4, 3)))
    assert gx.shape == x.shape
    assert layer.grads["W"].shape == (5, 3) and layer.grads["b"].shape == (3,)


def test_dense_init_bound():
    layer = Dense(100, 50, np.random.default_rng(0))
    assert np.abs(layer.params["W"]).max() <= 0.1 and layer.params["W"].dtype == np.float32


@pytest.mark.parametrize("row", gc.check_all_layers(seed=0), ids=lambda r: f"{r['check']}-{r['tensor']}")
def test_layer_gradients(row):
    assert row["rel_error"] < TOL


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_layer_gradients_other_seeds(seed):
    assert max(r["rel_error"] for r in gc.check_all_layers(seed)) < TOL


def test_sigmoid_is_stable_at_extremes():
    x = np.array([-1000.0, -50.0, 0.0, 50.0, 1000.0])
    s = sigmoid(x)
    assert np.all(np.isfinite(s))
    assert s[0] == 0.0 and s[2] == 0.5 and s[-1] == 1.0


def test_relu_and_sigmoid_backward_formulas():
    x = np.array([[-2.0, -0.1, 0.3, 4.0]])
    relu = ReLU()
    relu.forward(x)
    np.testing.assert_array_equal(relu.backward(np.ones_like(x)), [[0, 0, 1, 1]])
    sig = Sigmoid()
    s = sig.forward(x)
    np.testing.assert_allclose(sig.backward(np.ones_like(x)), s * (1 - s))


def test_masked_dense_is_autoregressive():
    """Output j must not depend on inputs j, j+1, ..."""
    d = 6
    layer = MaskedDense(MaskedDense.autoregressive_mask(d), np.float64)
    layer.params["W"][...] = np.random.default_rng(0).standard_normal((d, d))
    x = np.random.default_rng(1).standard_normal((1, d))
    base = layer.forward(x)
    for j in range(d):
        x2 = x.copy()
        x2[0, j] += 1.0
        changed = np.abs(layer.forward(x2) - base)[0] > 0
        assert not changed[: j + 1].any()


def test_mlp_structure():
    net = mlp([784, 256, 10], np.random.default_rng(0))
    kinds = [type(l).__name__ for l in net.layers]
    assert kinds == ["Dense", "ReLU", "Dense"]
    assert len(net.parameters()) == 4


def test_chunked_binarisation_matches_one_draw():
    """Drawing the uniforms in row chunks consumes the generator exactly like one big draw."""
    from npvae.data import binarise
    x = np.random.default_rng(0).random((1234, 20)).astype(np.float32)
    big = (np.random.default_rng(5).random(x.shape) < x).astype(np.float32)
    np.testing.assert_array_equal(binarise(x, np.random.default_rng(5), chunk=100), big)
    np.testing.assert_array_equal(binarise(x, np.random.default_rng(5), np.uint8), big)
