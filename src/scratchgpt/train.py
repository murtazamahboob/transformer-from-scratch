"""Training loop (mini-batch) and text generation for the tiny GPT."""

import numpy as np

from .math_utils import softmax
from .model import GPT
from .optim import Adam


def sample_batch(data: np.ndarray, block_size: int, batch_size: int, rng) -> np.ndarray:
    starts = rng.integers(0, len(data) - block_size - 1, size=batch_size)
    return np.stack([data[s : s + block_size + 1] for s in starts])


def train(
    model: GPT,
    train_data: np.ndarray,
    steps: int = 300,
    batch_size: int = 16,
    lr: float = 5e-3,
    seed: int = 123,
    log_every: int = 0,
) -> list:
    """Train on random mini-batches; returns the per-step loss history."""
    rng = np.random.default_rng(seed)
    opt = Adam(model.params, lr=lr)
    history = []
    for step in range(steps):
        batch = sample_batch(train_data, model.cfg.block_size, batch_size, rng)
        loss, grads = model.loss_and_grads(batch)
        opt.step(model.params, grads)
        history.append(loss)
        if log_every and (step % log_every == 0 or step == steps - 1):
            print(f"step {step:4d}  loss {loss:.4f}")
    return history


def evaluate_perplexity(model: GPT, data: np.ndarray, stride: int = 32) -> float:
    """Held-out perplexity over windows spanning the data."""
    block = model.cfg.block_size
    losses = []
    for start in range(0, len(data) - block - 1, stride):
        window = data[start : start + block + 1]
        losses.append(model.loss_only(window))
    return float(np.exp(np.mean(losses)))


def generate(
    model: GPT,
    prompt_idx: np.ndarray,
    n_new: int = 60,
    temperature: float = 0.0,
    seed: int = 99,
) -> np.ndarray:
    """Generate n_new tokens. temperature=0 means greedy decoding."""
    rng = np.random.default_rng(seed)
    idx = list(int(i) for i in prompt_idx)
    block = model.cfg.block_size
    for _ in range(n_new):
        context = np.array(idx[-block:], dtype=np.int64)
        logits, _ = model.forward(context)
        last = logits[-1]
        if temperature <= 0:
            nxt = int(np.argmax(last))
        else:
            probs = softmax(last / temperature)
            nxt = int(rng.choice(len(probs), p=probs))
        idx.append(nxt)
    return np.array(idx, dtype=np.int64)
