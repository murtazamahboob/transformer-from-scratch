"""Character n-gram baseline with add-k smoothing (from scratch)."""

import numpy as np


class NGramModel:
    """Order-n character model: P(next | previous n-1 chars)."""

    def __init__(self, vocab_size: int, order: int = 3, k: float = 0.1):
        if order < 1:
            raise ValueError("order must be >= 1")
        self.vocab_size = vocab_size
        self.order = order
        self.k = k
        self.counts: dict = {}
        self.context_counts: dict = {}

    def fit(self, data: np.ndarray) -> "NGramModel":
        n = self.order
        for i in range(n - 1, len(data)):
            ctx = tuple(int(x) for x in data[i - (n - 1) : i]) if n > 1 else ()
            nxt = int(data[i])
            self.counts.setdefault(ctx, np.zeros(self.vocab_size))[nxt] += 1
            self.context_counts[ctx] = self.context_counts.get(ctx, 0) + 1
        return self

    def log_prob(self, data: np.ndarray) -> float:
        """Total log-probability of data under the model (natural log)."""
        n = self.order
        total = 0.0
        for i in range(n - 1, len(data)):
            ctx = tuple(int(x) for x in data[i - (n - 1) : i]) if n > 1 else ()
            nxt = int(data[i])
            counts = self.counts.get(ctx)
            if counts is None:
                p = 1.0 / self.vocab_size
            else:
                p = (counts[nxt] + self.k) / (
                    self.context_counts[ctx] + self.k * self.vocab_size
                )
            total += np.log(p)
        return float(total)

    def perplexity(self, data: np.ndarray) -> float:
        n_tokens = len(data) - (self.order - 1)
        return float(np.exp(-self.log_prob(data) / n_tokens))
