"""Seeded ground-truth benchmark: every gate must pass.

Gates:
1. Training loss improves by at least 30% (first-10 mean vs last-10 mean).
2. Held-out perplexity beats the character-trigram baseline.
3. Causal mask holds (changing the last token leaves earlier logits exact).
4. Attention rows sum to 1.
5. Finite-difference gradient check passes on a tiny config.
6. Training is deterministic (same seed -> identical final loss).
"""

import numpy as np

from .data import CharVocab, generate_corpus, split_corpus
from .model import GPT, GPTConfig
from .ngram import NGramModel
from .train import evaluate_perplexity, train


def gradient_check(seed: int = 5, n_params: int = 24, eps: float = 1e-5) -> float:
    """Max relative error between analytic and numeric gradients."""
    cfg = GPTConfig(vocab_size=11, d_model=8, n_head=2, n_layer=1, d_ff=16, block_size=6)
    model = GPT(cfg, seed=seed)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, cfg.vocab_size, size=7)
    _, grads = model.loss_and_grads(idx)
    keys = sorted(model.params.keys())
    worst = 0.0
    checked = 0
    for key in keys:
        arr = model.params[key]
        flat = arr.ravel()
        picks = rng.choice(len(flat), size=min(3, len(flat)), replace=False)
        for j in picks:
            if checked >= n_params:
                break
            orig = flat[j]
            flat[j] = orig + eps
            lp = model.loss_only(idx)
            flat[j] = orig - eps
            lm = model.loss_only(idx)
            flat[j] = orig
            numeric = (lp - lm) / (2 * eps)
            analytic = grads[key].ravel()[j]
            denom = max(1e-8, abs(numeric) + abs(analytic))
            worst = max(worst, abs(numeric - analytic) / denom)
            checked += 1
        if checked >= n_params:
            break
    return worst


def run_benchmark(steps: int = 400, seed: int = 42) -> dict:
    corpus = generate_corpus()
    vocab = CharVocab(corpus)
    train_text, held_text = split_corpus(corpus)
    train_data = vocab.encode(train_text)
    held_data = vocab.encode(held_text)

    cfg = GPTConfig(vocab_size=len(vocab))
    model = GPT(cfg, seed=seed)
    history = train(model, train_data, steps=steps)

    first = float(np.mean(history[:10]))
    last = float(np.mean(history[-10:]))
    gpt_ppl = evaluate_perplexity(model, held_data)
    tri = NGramModel(len(vocab), order=3).fit(train_data)
    tri_ppl = tri.perplexity(held_data)

    # Causal mask: change last input token, earlier logits must not move.
    probe = held_data[: cfg.block_size].copy()
    logits_a, _, attns = model.forward(probe, return_attn=True)
    probe2 = probe.copy()
    probe2[-1] = (probe2[-1] + 1) % len(vocab)
    logits_b, _ = model.forward(probe2)
    causal_ok = bool(np.allclose(logits_a[:-1], logits_b[:-1], atol=1e-9))
    rows_ok = bool(
        np.allclose(attns[0].sum(axis=-1), 1.0, atol=1e-9)
    )

    grad_err = gradient_check()

    model2 = GPT(cfg, seed=seed)
    history2 = train(model2, train_data, steps=steps)
    deterministic = bool(history[-1] == history2[-1])

    gates = {
        "loss_improves_30pct": last < 0.7 * first,
        "beats_trigram": gpt_ppl < tri_ppl,
        "causal_mask": causal_ok,
        "attention_rows_sum_to_1": rows_ok,
        "gradient_check": grad_err < 1e-3,
        "deterministic": deterministic,
    }
    return {
        "gates": gates,
        "all_pass": all(gates.values()),
        "loss_first10": first,
        "loss_last10": last,
        "gpt_perplexity": gpt_ppl,
        "trigram_perplexity": tri_ppl,
        "grad_max_rel_err": grad_err,
        "vocab_size": len(vocab),
        "num_params": model.num_params(),
    }
