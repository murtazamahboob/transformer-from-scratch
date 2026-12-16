"""End-to-end demo: train the tiny GPT, compare with a trigram, generate text.

Run from the project root:  python examples/demo.py
Writes outputs/report.json and outputs/attention.svg.
"""

import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np

from scratchgpt.data import CharVocab, generate_corpus, split_corpus
from scratchgpt.model import GPT, GPTConfig
from scratchgpt.ngram import NGramModel
from scratchgpt.train import evaluate_perplexity, generate, train
from scratchgpt.viz import attention_svg


def main() -> int:
    corpus = generate_corpus()
    vocab = CharVocab(corpus)
    train_text, held_text = split_corpus(corpus)
    train_data = vocab.encode(train_text)
    held_data = vocab.encode(held_text)

    cfg = GPTConfig(vocab_size=len(vocab))
    model = GPT(cfg, seed=42)
    print(f"vocab {len(vocab)} chars | params {model.num_params():,} | "
          f"train {len(train_data):,} chars | held-out {len(held_data):,} chars")

    history = train(model, train_data, steps=400, log_every=100)
    gpt_ppl = evaluate_perplexity(model, held_data)
    tri_ppl = NGramModel(len(vocab), order=3).fit(train_data).perplexity(held_data)
    print(f"held-out perplexity: transformer {gpt_ppl:.2f} vs trigram {tri_ppl:.2f}")

    samples = {}
    for prompt in ("the cat", "the cats", "when the bell", "count with me: one"):
        out = generate(model, vocab.encode(prompt), n_new=48, temperature=0.0)
        text = vocab.decode(out)
        samples[prompt] = text
        print(f"\n[{prompt}] -> {text}")

    os.makedirs("outputs", exist_ok=True)
    probe = held_data[: cfg.block_size]
    _, _, attns = model.forward(probe, return_attn=True)
    tokens = [vocab.itos[int(i)] for i in probe]
    with open("outputs/attention.svg", "w") as f:
        f.write(attention_svg(attns[-1][0], tokens, title="last layer, head 0"))

    report = {
        "vocab_size": len(vocab),
        "num_params": model.num_params(),
        "train_chars": int(len(train_data)),
        "heldout_chars": int(len(held_data)),
        "loss_first": float(history[0]),
        "loss_last": float(history[-1]),
        "gpt_perplexity": gpt_ppl,
        "trigram_perplexity": tri_ppl,
        "samples": samples,
    }
    with open("outputs/report.json", "w") as f:
        json.dump(report, f, indent=2)
    print("\nwrote outputs/report.json and outputs/attention.svg")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
