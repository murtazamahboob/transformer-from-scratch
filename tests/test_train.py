import numpy as np

from scratchgpt.data import CharVocab, generate_corpus, split_corpus
from scratchgpt.model import GPT, GPTConfig
from scratchgpt.ngram import NGramModel
from scratchgpt.train import evaluate_perplexity, generate, train


def _setup():
    corpus = generate_corpus()
    vocab = CharVocab(corpus)
    train_text, held_text = split_corpus(corpus)
    return vocab, vocab.encode(train_text), vocab.encode(held_text)


def test_corpus_is_deterministic():
    assert generate_corpus() == generate_corpus()


def test_split_is_disjoint_and_complete():
    corpus = generate_corpus(n_lines=100)
    train_text, held_text = split_corpus(corpus)
    train_lines = train_text.split("\n")
    held_lines = held_text.split("\n")
    assert len(train_lines) + len(held_lines) == 100
    assert len(held_lines) == 15


def test_vocab_roundtrip():
    corpus = generate_corpus(n_lines=50)
    vocab = CharVocab(corpus)
    assert vocab.decode(vocab.encode(corpus[:200])) == corpus[:200]


def test_training_reduces_loss():
    vocab, train_data, _ = _setup()
    model = GPT(GPTConfig(vocab_size=len(vocab)), seed=42)
    history = train(model, train_data, steps=120)
    assert np.mean(history[-10:]) < 0.8 * np.mean(history[:10])


def test_training_is_deterministic():
    vocab, train_data, _ = _setup()
    cfg = GPTConfig(vocab_size=len(vocab))
    h1 = train(GPT(cfg, seed=42), train_data, steps=30)
    h2 = train(GPT(cfg, seed=42), train_data, steps=30)
    assert h1[-1] == h2[-1]


def test_transformer_beats_trigram():
    vocab, train_data, held_data = _setup()
    model = GPT(GPTConfig(vocab_size=len(vocab)), seed=42)
    train(model, train_data, steps=400)
    gpt_ppl = evaluate_perplexity(model, held_data)
    tri_ppl = NGramModel(len(vocab), order=3).fit(train_data).perplexity(held_data)
    assert gpt_ppl < tri_ppl


def test_ngram_perplexity_sane():
    vocab, train_data, held_data = _setup()
    tri = NGramModel(len(vocab), order=3).fit(train_data)
    ppl = tri.perplexity(held_data)
    assert 1.0 < ppl < len(vocab)


def test_generate_greedy_is_deterministic():
    vocab, train_data, _ = _setup()
    model = GPT(GPTConfig(vocab_size=len(vocab)), seed=42)
    train(model, train_data, steps=60)
    prompt = vocab.encode("the cat")
    a = generate(model, prompt, n_new=20, temperature=0.0)
    b = generate(model, prompt, n_new=20, temperature=0.0)
    assert np.array_equal(a, b)
    assert len(a) == len(prompt) + 20
    assert set(int(i) for i in a) <= set(range(len(vocab)))


def test_generate_sampling_is_seeded():
    vocab, train_data, _ = _setup()
    model = GPT(GPTConfig(vocab_size=len(vocab)), seed=42)
    train(model, train_data, steps=60)
    prompt = vocab.encode("when the")
    a = generate(model, prompt, n_new=15, temperature=0.8, seed=7)
    b = generate(model, prompt, n_new=15, temperature=0.8, seed=7)
    assert np.array_equal(a, b)
