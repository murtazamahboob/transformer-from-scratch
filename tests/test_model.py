import numpy as np
import pytest

from scratchgpt.benchmark import gradient_check
from scratchgpt.model import GPT, GPTConfig


def tiny_cfg():
    return GPTConfig(vocab_size=13, d_model=16, n_head=4, n_layer=2, d_ff=32, block_size=8)


def test_forward_shape():
    cfg = tiny_cfg()
    model = GPT(cfg, seed=1)
    idx = np.arange(8) % cfg.vocab_size
    logits, _ = model.forward(idx)
    assert logits.shape == (8, cfg.vocab_size)


def test_forward_rejects_overlong_sequence():
    cfg = tiny_cfg()
    model = GPT(cfg, seed=1)
    with pytest.raises(ValueError):
        model.forward(np.zeros(cfg.block_size + 1, dtype=int))


def test_config_rejects_indivisible_heads():
    with pytest.raises(ValueError):
        GPTConfig(vocab_size=5, d_model=10, n_head=3)


def test_attention_rows_sum_to_1():
    cfg = tiny_cfg()
    model = GPT(cfg, seed=2)
    idx = np.arange(8) % cfg.vocab_size
    _, _, attns = model.forward(idx, return_attn=True)
    for layer_attn in attns:
        assert np.allclose(layer_attn.sum(axis=-1), 1.0, atol=1e-9)


def test_causal_mask_blocks_future():
    cfg = tiny_cfg()
    model = GPT(cfg, seed=3)
    idx = np.arange(8) % cfg.vocab_size
    logits_a, _ = model.forward(idx)
    idx2 = idx.copy()
    idx2[-1] = (idx2[-1] + 1) % cfg.vocab_size
    logits_b, _ = model.forward(idx2)
    # Changing the last input token must not change earlier positions.
    assert np.allclose(logits_a[:-1], logits_b[:-1], atol=1e-9)
    assert not np.allclose(logits_a[-1], logits_b[-1])


def test_gradient_check_passes():
    assert gradient_check() < 1e-3


def test_save_load_roundtrip(tmp_path):
    cfg = tiny_cfg()
    model = GPT(cfg, seed=4)
    path = str(tmp_path / "model.json")
    model.save(path)
    loaded = GPT.load(path)
    idx = np.arange(8) % cfg.vocab_size
    a, _ = model.forward(idx)
    b, _ = loaded.forward(idx)
    assert np.allclose(a, b, atol=1e-12)


def test_num_params_positive():
    model = GPT(tiny_cfg(), seed=0)
    assert model.num_params() > 1000
