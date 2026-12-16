"""Command-line interface: train / generate / benchmark."""

import argparse
import json
import os

import numpy as np

from .benchmark import run_benchmark
from .data import CharVocab, generate_corpus, split_corpus
from .model import GPT, GPTConfig
from .ngram import NGramModel
from .train import evaluate_perplexity, generate, train
from .viz import attention_svg


def _build(seed: int = 42):
    corpus = generate_corpus()
    vocab = CharVocab(corpus)
    train_text, held_text = split_corpus(corpus)
    cfg = GPTConfig(vocab_size=len(vocab))
    return vocab, vocab.encode(train_text), vocab.encode(held_text), GPT(cfg, seed=seed)


def cmd_train(args) -> int:
    vocab, train_data, held_data, model = _build()
    history = train(model, train_data, steps=args.steps, log_every=50)
    gpt_ppl = evaluate_perplexity(model, held_data)
    tri_ppl = NGramModel(len(vocab), order=3).fit(train_data).perplexity(held_data)
    print(f"final loss {history[-1]:.4f}")
    print(f"held-out perplexity: transformer {gpt_ppl:.2f} vs trigram {tri_ppl:.2f}")
    os.makedirs("outputs", exist_ok=True)
    model.save("outputs/model.json")
    print("saved outputs/model.json")
    return 0


def cmd_generate(args) -> int:
    vocab, train_data, _, model = _build()
    train(model, train_data, steps=args.steps)
    prompt = vocab.encode(args.prompt)
    out = generate(
        model, prompt, n_new=args.n, temperature=args.temperature, seed=args.seed
    )
    print(vocab.decode(out))
    return 0


def cmd_benchmark(args) -> int:
    result = run_benchmark(steps=args.steps)
    for name, ok in result["gates"].items():
        print(f"{'PASS' if ok else 'FAIL'}  {name}")
    print(
        f"perplexity: transformer {result['gpt_perplexity']:.2f} "
        f"vs trigram {result['trigram_perplexity']:.2f}"
    )
    print(f"grad check max rel err: {result['grad_max_rel_err']:.2e}")
    print("ALL PASS" if result["all_pass"] else "SOME GATES FAILED")
    return 0 if result["all_pass"] else 1


def cmd_attention(args) -> int:
    vocab, train_data, held_data, model = _build()
    train(model, train_data, steps=args.steps)
    probe = held_data[: model.cfg.block_size]
    _, _, attns = model.forward(probe, return_attn=True)
    tokens = [vocab.itos[int(i)] for i in probe]
    svg = attention_svg(attns[-1][0], tokens, title="last layer, head 0")
    os.makedirs("outputs", exist_ok=True)
    with open("outputs/attention.svg", "w") as f:
        f.write(svg)
    print("saved outputs/attention.svg")
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="scratchgpt")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("train")
    p.add_argument("--steps", type=int, default=400)
    p.set_defaults(fn=cmd_train)

    p = sub.add_parser("generate")
    p.add_argument("--prompt", default="the cat")
    p.add_argument("--n", type=int, default=60)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=99)
    p.add_argument("--steps", type=int, default=400)
    p.set_defaults(fn=cmd_generate)

    p = sub.add_parser("benchmark")
    p.add_argument("--steps", type=int, default=400)
    p.set_defaults(fn=cmd_benchmark)

    p = sub.add_parser("attention")
    p.add_argument("--steps", type=int, default=400)
    p.set_defaults(fn=cmd_attention)

    args = parser.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
