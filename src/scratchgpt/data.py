"""Synthetic character corpus, generated in code with a fixed seed.

The corpus is built from sentence templates with two kinds of structure a
character trigram cannot fully capture:

1. Subject/verb agreement several characters apart
   ("the cat runs" vs "the cats run").
2. Opening/closing word agreement across the sentence
   ("when the bell rings, the town wakes" — the closing verb is tied to
   the opening noun).

No real text is used; every word below was invented for this project or is
a plain common noun/verb in a fictional template.
"""

import numpy as np

_SINGULAR = [
    ("cat", "runs", "sleeps", "hunts"),
    ("dog", "runs", "sleeps", "digs"),
    ("bird", "flies", "sings", "hops"),
    ("fox", "runs", "hides", "hunts"),
    ("owl", "flies", "watches", "hoots"),
    ("bear", "walks", "sleeps", "fishes"),
    ("deer", "runs", "grazes", "leaps"),
    ("wolf", "runs", "howls", "hunts"),
    ("hare", "hops", "hides", "runs"),
    ("frog", "hops", "croaks", "swims"),
    ("goat", "climbs", "grazes", "bleats"),
    ("mouse", "hides", "nibbles", "runs"),
]
_PLURAL = [
    ("cats", "run", "sleep", "hunt"),
    ("dogs", "run", "sleep", "dig"),
    ("birds", "fly", "sing", "hop"),
    ("foxes", "run", "hide", "hunt"),
    ("owls", "fly", "watch", "hoot"),
    ("bears", "walk", "sleep", "fish"),
    ("deer", "run", "graze", "leap"),
    ("wolves", "run", "howl", "hunt"),
    ("hares", "hop", "hide", "run"),
    ("frogs", "hop", "croak", "swim"),
    ("goats", "climb", "graze", "bleat"),
    ("mice", "hide", "nibble", "run"),
]
_PLACES = [
    "garden", "forest", "village", "harbour", "meadow",
    "market", "valley", "island", "desert", "orchard",
]
_TIMES = ["at dawn", "at noon", "at dusk", "at night"]
_OPENERS = [
    ("bell", "rings", "town", "wakes"),
    ("sun", "rises", "field", "glows"),
    ("rain", "falls", "river", "rises"),
    ("wind", "blows", "tree", "bends"),
    ("moon", "climbs", "lake", "shines"),
    ("snow", "falls", "hill", "whitens"),
    ("tide", "turns", "shore", "gleams"),
    ("star", "fades", "sky", "brightens"),
]
_NUMBERS = ["one", "two", "three", "four", "five", "six", "seven", "eight"]


def _sentence(rng: np.random.Generator) -> str:
    kind = int(rng.integers(0, 4))
    if kind == 0:
        animal, v1, v2, _ = _SINGULAR[int(rng.integers(0, len(_SINGULAR)))]
        verb = v1 if rng.random() < 0.5 else v2
        place = _PLACES[int(rng.integers(0, len(_PLACES)))]
        time = _TIMES[int(rng.integers(0, len(_TIMES)))]
        return f"the {animal} {verb} in the {place} {time}."
    if kind == 1:
        animal, v1, v2, _ = _PLURAL[int(rng.integers(0, len(_PLURAL)))]
        verb = v1 if rng.random() < 0.5 else v2
        place = _PLACES[int(rng.integers(0, len(_PLACES)))]
        time = _TIMES[int(rng.integers(0, len(_TIMES)))]
        return f"the {animal} {verb} in the {place} {time}."
    if kind == 2:
        n1, v1, n2, v2 = _OPENERS[int(rng.integers(0, len(_OPENERS)))]
        return f"when the {n1} {v1}, the {n2} {v2}."
    start = int(rng.integers(0, 4))
    seq = " ".join(_NUMBERS[start : start + 5])
    return f"count with me: {seq}."


def generate_corpus(n_lines: int = 1200, seed: int = 7) -> str:
    """Return the full corpus text (lines joined by newlines)."""
    rng = np.random.default_rng(seed)
    return "\n".join(_sentence(rng) for _ in range(n_lines))


class CharVocab:
    """Character vocabulary built from a text sample."""

    def __init__(self, text: str):
        self.chars = sorted(set(text))
        self.stoi = {c: i for i, c in enumerate(self.chars)}
        self.itos = {i: c for c, i in self.stoi.items()}

    def __len__(self) -> int:
        return len(self.chars)

    def encode(self, text: str) -> np.ndarray:
        return np.array([self.stoi[c] for c in text], dtype=np.int64)

    def decode(self, idx) -> str:
        return "".join(self.itos[int(i)] for i in idx)


def split_corpus(text: str, heldout_frac: float = 0.15, seed: int = 11):
    """Split lines into (train_text, heldout_text), deterministically."""
    lines = text.split("\n")
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(lines))
    n_held = int(len(lines) * heldout_frac)
    held = sorted(order[:n_held].tolist())
    train = sorted(order[n_held:].tolist())
    train_text = "\n".join(lines[i] for i in train)
    held_text = "\n".join(lines[i] for i in held)
    return train_text, held_text


def sample_window(data: np.ndarray, block_size: int, rng: np.random.Generator) -> np.ndarray:
    """Sample one contiguous window of block_size+1 tokens."""
    start = int(rng.integers(0, len(data) - block_size - 1))
    return data[start : start + block_size + 1]
