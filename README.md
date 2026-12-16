# Transformer from Scratch — GPT Language Model in Pure NumPy

A decoder-only **transformer language model implemented from scratch in pure NumPy** — multi-head causal self-attention, sinusoidal positional encoding, pre-norm residual blocks, GELU feed-forward layers, hand-written backpropagation and an Adam optimizer written from scratch. No PyTorch, no TensorFlow, no dataset download, no API key. The model trains on a bundled synthetic character corpus generated in code and is benchmarked against a character-trigram baseline built from scratch.

## Features

- **Multi-head causal self-attention** — scaled dot-product attention with a causal mask, split into heads, with attention weights exportable as an SVG heatmap.
- **Full transformer stack** — token embeddings + sinusoidal positional encoding, pre-norm residual blocks (LayerNorm → attention → residual, LayerNorm → GELU feed-forward → residual), final LayerNorm and a linear language-model head.
- **Hand-written backpropagation** — every gradient (attention, layer norm, GELU, embeddings) derived and implemented manually in float64, verified by a finite-difference gradient check.
- **Adam optimizer from scratch** over a plain parameter dict, with mini-batch training.
- **Synthetic corpus with real structure** — template sentences with subject/verb agreement ("the cat runs" vs "the cats run") and opening/closing word agreement across the sentence, generated deterministically in code. No real text.
- **Trigram baseline from scratch** — character n-gram model with add-k smoothing for an honest perplexity comparison.
- **Generation** — greedy and temperature sampling, seeded and deterministic.
- **Seeded benchmark** — six gates: loss improves ≥30%, beats the trigram, causal mask holds exactly, attention rows sum to 1, gradient check passes, training is bit-for-bit deterministic.

## Architecture

```
tokens ─► token embedding + sinusoidal positions
        ─► [ LayerNorm ─► multi-head causal attention ─► + residual ]
        ─► [ LayerNorm ─► GELU feed-forward (4x)      ─► + residual ]  x2 blocks
        ─► LayerNorm ─► linear head ─► next-token logits
```

Default config: `d_model=32`, `n_head=4`, `n_layer=2`, `d_ff=128`, `block_size=48`, character vocabulary (29 symbols). Training uses mini-batches of 16 windows with Adam (lr 5e-3).

## Installation

```bash
pip install -r requirements.txt
pip install -e .   # for the `scratchgpt` CLI / `python -m scratchgpt`
```

Requires Python 3.10+ and NumPy. Everything runs offline. (The demo and test suite also work without installing the package: the demo inserts `src/` into the path and pytest is configured with `pythonpath = ["src"]`.)

## Usage

```bash
# Train and save the model
python -m scratchgpt train --steps 400

# Generate text (greedy by default)
python -m scratchgpt generate --prompt "the cat" --n 60
python -m scratchgpt generate --prompt "when the bell" --temperature 0.8

# Run the seeded benchmark (all six gates)
python -m scratchgpt benchmark

# Export an attention heatmap
python -m scratchgpt attention

# Full demo: train, compare perplexities, generate, write outputs/
python examples/demo.py
```

## Example output

```
vocab 29 chars | params 27,357 | train 39,847 chars | held-out 7,069 chars
held-out perplexity: transformer 1.79 vs trigram 2.20
```

Greedy samples after 400 steps are recognizably template-shaped but imperfect — the counting sequence comes out exact ("count with me: one two three four five."), while animal sentences still garble some words ("the cats at noon." then a misspelled next line). That is the honest state of a 27k-parameter character model after 400 steps; see `outputs/report.json` after running the demo for the exact seeded samples.

## Benchmark gates

| Gate | Check |
|---|---|
| Loss improves | last-10 mean < 70% of first-10 mean |
| Beats trigram | held-out perplexity below the n-gram baseline |
| Causal mask | changing the last token leaves earlier logits bit-identical |
| Attention rows | every row sums to 1 |
| Gradient check | max relative error < 1e-3 vs finite differences |
| Deterministic | same seed → identical final loss |

## Honest limitations

- The corpus is **template-generated**, so beating the trigram proves the implementation learns the planted structure — it says nothing about real-world language modelling quality.
- The model is tiny (character-level, ~27k parameters) and trains on CPU in float64; it is a teaching-grade implementation, not a production LM. Greedy samples after the default 400 steps still garble some words.
- Perplexity is measured on held-out lines from the same templates; paraphrases outside the template grammar are out of scope by design.

## Tech stack

Python 3.10+, NumPy only. No deep-learning framework, no external data, no network.

## Project structure

```
src/scratchgpt/
  model.py       GPT model: forward + hand-written backward
  math_utils.py  softmax, GELU (+grad), layer norm, sinusoidal positions
  optim.py       Adam from scratch
  data.py        synthetic corpus generator + character vocabulary
  ngram.py       character n-gram baseline with add-k smoothing
  train.py       mini-batch training loop, perplexity, generation
  viz.py         attention heatmap as standalone SVG
  benchmark.py   six seeded benchmark gates + gradient check
  cli.py         train / generate / benchmark / attention commands
tests/           pytest suite (math, model, training)
examples/demo.py end-to-end demo writing outputs/report.json + attention.svg
```

## License

MIT
