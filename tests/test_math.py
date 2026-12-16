import numpy as np
import pytest

from scratchgpt.math_utils import (
    gelu,
    gelu_grad,
    layernorm_backward,
    layernorm_forward,
    sinusoidal_positions,
    softmax,
)


def test_softmax_rows_sum_to_1():
    x = np.array([[1.0, 2.0, 3.0], [0.0, 0.0, 0.0]])
    p = softmax(x, axis=-1)
    assert np.allclose(p.sum(axis=-1), 1.0)
    assert np.allclose(p[1], 1 / 3)


def test_softmax_stable_for_large_values():
    p = softmax(np.array([1000.0, 1001.0]))
    assert np.all(np.isfinite(p))
    assert p[1] > p[0]


def test_gelu_grad_matches_finite_difference():
    x = np.linspace(-3, 3, 13)
    eps = 1e-6
    numeric = (gelu(x + eps) - gelu(x - eps)) / (2 * eps)
    assert np.allclose(gelu_grad(x), numeric, atol=1e-5)


def test_layernorm_output_has_zero_mean_unit_var():
    rng = np.random.default_rng(0)
    x = rng.standard_normal((4, 16)) * 3 + 2
    y, _ = layernorm_forward(x, np.ones(16), np.zeros(16))
    assert np.allclose(y.mean(axis=-1), 0, atol=1e-9)
    assert np.allclose(y.var(axis=-1), 1, atol=1e-4)


def test_layernorm_backward_matches_finite_difference():
    rng = np.random.default_rng(1)
    x = rng.standard_normal((3, 8))
    g = rng.standard_normal(8)
    b = rng.standard_normal(8)
    dy = rng.standard_normal((3, 8))
    _, cache = layernorm_forward(x, g, b)
    dx, dg, db = layernorm_backward(dy, cache)
    eps = 1e-6

    def loss(xx, gg, bb):
        y, _ = layernorm_forward(xx, gg, bb)
        return float(np.sum(y * dy))

    for arr, grad in ((x, dx), (g, dg), (b, db)):
        flat = arr.ravel()
        gflat = grad.ravel()
        for j in range(0, len(flat), 5):
            orig = flat[j]
            flat[j] = orig + eps
            lp = loss(x, g, b)
            flat[j] = orig - eps
            lm = loss(x, g, b)
            flat[j] = orig
            assert abs((lp - lm) / (2 * eps) - gflat[j]) < 1e-5


def test_sinusoidal_positions_shape_and_first_row():
    pe = sinusoidal_positions(10, 8)
    assert pe.shape == (10, 8)
    # position 0: sin(0)=0 on even dims, cos(0)=1 on odd dims
    assert np.allclose(pe[0, 0::2], 0.0)
    assert np.allclose(pe[0, 1::2], 1.0)
