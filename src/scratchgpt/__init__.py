"""Transformer from scratch: a tiny decoder-only language model in pure NumPy.

Scaled dot-product + multi-head causal self-attention, sinusoidal positional
encoding, pre-norm residual blocks, GELU feed-forward layers and Adam — all
implemented by hand, including backpropagation. No PyTorch, no dataset
download, no API key. Trained on a bundled synthetic corpus generated in
code with a fixed seed.
"""

__version__ = "1.0.0"
