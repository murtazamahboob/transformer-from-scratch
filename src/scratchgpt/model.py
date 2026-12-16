"""Decoder-only transformer (GPT-style) with hand-written backpropagation.

Architecture (pre-norm, as in GPT-2):
    x = token_embedding + sinusoidal_positions
    for each block:
        x = x + MultiHeadCausalAttention(LayerNorm(x))
        x = x + FeedForward(LayerNorm(x))        # GELU, 4x expansion
    logits = Linear(LayerNorm(x))

Forward/backward operate on a mini-batch (B, T) so training converges in
hundreds of steps; a single sequence (T,) is accepted and returned without
the batch axis. All arithmetic is float64, which makes the
finite-difference gradient check in the test suite meaningful.
"""

import json

import numpy as np

from .math_utils import (
    gelu,
    gelu_grad,
    layernorm_backward,
    layernorm_forward,
    sinusoidal_positions,
    softmax,
)


class GPTConfig:
    def __init__(
        self,
        vocab_size: int,
        d_model: int = 32,
        n_head: int = 4,
        n_layer: int = 2,
        d_ff: int = 128,
        block_size: int = 48,
    ):
        if d_model % n_head != 0:
            raise ValueError("d_model must be divisible by n_head")
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.n_head = n_head
        self.n_layer = n_layer
        self.d_ff = d_ff
        self.block_size = block_size

    @property
    def d_head(self) -> int:
        return self.d_model // self.n_head

    def to_dict(self) -> dict:
        return dict(vars(self))

    @classmethod
    def from_dict(cls, d: dict) -> "GPTConfig":
        return cls(**d)


def _init_params(cfg: GPTConfig, rng: np.random.Generator) -> dict:
    D, F, V = cfg.d_model, cfg.d_ff, cfg.vocab_size

    def w(fan_in, fan_out, scale=None):
        s = scale if scale is not None else np.sqrt(2.0 / fan_in)
        return (rng.standard_normal((fan_in, fan_out)) * s).astype(np.float64)

    p = {
        "tok_emb": (rng.standard_normal((V, D)) * 0.02).astype(np.float64),
        "lnf_g": np.ones(D),
        "lnf_b": np.zeros(D),
        "head_w": w(D, V, scale=0.02),
        "head_b": np.zeros(V),
    }
    for i in range(cfg.n_layer):
        pre = f"l{i}_"
        p[pre + "ln1_g"] = np.ones(D)
        p[pre + "ln1_b"] = np.zeros(D)
        p[pre + "wq"] = w(D, D)
        p[pre + "wk"] = w(D, D)
        p[pre + "wv"] = w(D, D)
        p[pre + "wo"] = w(D, D)
        p[pre + "bq"] = np.zeros(D)
        p[pre + "bk"] = np.zeros(D)
        p[pre + "bv"] = np.zeros(D)
        p[pre + "bo"] = np.zeros(D)
        p[pre + "ln2_g"] = np.ones(D)
        p[pre + "ln2_b"] = np.zeros(D)
        p[pre + "w1"] = w(D, F)
        p[pre + "b1"] = np.zeros(F)
        p[pre + "w2"] = w(F, D)
        p[pre + "b2"] = np.zeros(D)
    return p


class GPT:
    """A tiny GPT trained by manual backprop + Adam (see optim.py)."""

    def __init__(self, cfg: GPTConfig, seed: int = 42):
        self.cfg = cfg
        rng = np.random.default_rng(seed)
        self.params = _init_params(cfg, rng)
        self._pe = sinusoidal_positions(cfg.block_size, cfg.d_model)

    # ------------------------------------------------------------------ fwd
    def forward(self, idx: np.ndarray, return_attn: bool = False):
        """idx: (T,) or (B, T) token ids.

        Returns (logits, cache[, attns]). Logits are (T, V) for a single
        sequence and (B, T, V) for a batch; attns are per-layer (H, T, T)
        or (B, H, T, T) accordingly.
        """
        cfg, p = self.cfg, self.params
        single = idx.ndim == 1
        if single:
            idx = idx[None, :]
        B, T = idx.shape
        if T > cfg.block_size:
            raise ValueError(f"sequence length {T} > block_size {cfg.block_size}")
        cache = {"idx": idx, "layers": []}
        attns = []

        x = p["tok_emb"][idx] + self._pe[:T]
        for li in range(cfg.n_layer):
            pre = f"l{li}_"
            lc = {}

            h, lc["ln1"] = layernorm_forward(x, p[pre + "ln1_g"], p[pre + "ln1_b"])
            lc["h1"] = h
            Q = h @ p[pre + "wq"] + p[pre + "bq"]
            K = h @ p[pre + "wk"] + p[pre + "bk"]
            V = h @ p[pre + "wv"] + p[pre + "bv"]
            dh = cfg.d_head
            Qh = Q.reshape(B, T, cfg.n_head, dh).transpose(0, 2, 1, 3)
            Kh = K.reshape(B, T, cfg.n_head, dh).transpose(0, 2, 1, 3)
            Vh = V.reshape(B, T, cfg.n_head, dh).transpose(0, 2, 1, 3)
            S = Qh @ Kh.transpose(0, 1, 3, 2) / np.sqrt(dh)
            mask = np.triu(np.ones((T, T), dtype=bool), k=1)
            S = np.where(mask[None, None, :, :], -1e9, S)
            P = softmax(S, axis=-1)
            Oh = P @ Vh
            O = Oh.transpose(0, 2, 1, 3).reshape(B, T, cfg.d_model)
            lc.update({"Qh": Qh, "Kh": Kh, "Vh": Vh, "P": P, "O": O})
            attn_out = O @ p[pre + "wo"] + p[pre + "bo"]
            x = x + attn_out
            attns.append(P[0] if single else P)

            h2, lc["ln2"] = layernorm_forward(x, p[pre + "ln2_g"], p[pre + "ln2_b"])
            lc["h2"] = h2
            z1 = h2 @ p[pre + "w1"] + p[pre + "b1"]
            a1 = gelu(z1)
            lc.update({"z1": z1, "a1": a1})
            ff_out = a1 @ p[pre + "w2"] + p[pre + "b2"]
            x = x + ff_out

            cache["layers"].append(lc)

        xf, cache["lnf"] = layernorm_forward(x, p["lnf_g"], p["lnf_b"])
        cache["xf"] = xf
        logits = xf @ p["head_w"] + p["head_b"]
        if single:
            logits = logits[0]
        if return_attn:
            return logits, cache, attns
        return logits, cache

    # ------------------------------------------------------------------ bwd
    def backward(self, cache: dict, dlogits: np.ndarray) -> dict:
        """dlogits: (B, T, V). Returns grads dict matching params."""
        cfg, p = self.cfg, self.params
        grads = {k: np.zeros_like(v) for k, v in p.items()}
        B, T, _ = dlogits.shape

        grads["head_w"] = cache["xf"].reshape(-1, cfg.d_model).T @ dlogits.reshape(-1, cfg.vocab_size)
        grads["head_b"] = np.sum(dlogits, axis=(0, 1))
        dxf = dlogits @ p["head_w"].T
        dx, dg, db = layernorm_backward(dxf, cache["lnf"])
        grads["lnf_g"], grads["lnf_b"] = dg, db

        dh = cfg.d_head
        for li in reversed(range(cfg.n_layer)):
            pre = f"l{li}_"
            lc = cache["layers"][li]

            dff = dx
            grads[pre + "w2"] = lc["a1"].reshape(-1, cfg.d_ff).T @ dff.reshape(-1, cfg.d_model)
            grads[pre + "b2"] = np.sum(dff, axis=(0, 1))
            da1 = dff @ p[pre + "w2"].T
            dz1 = da1 * gelu_grad(lc["z1"])
            grads[pre + "w1"] = lc["h2"].reshape(-1, cfg.d_model).T @ dz1.reshape(-1, cfg.d_ff)
            grads[pre + "b1"] = np.sum(dz1, axis=(0, 1))
            dh2 = dz1 @ p[pre + "w1"].T
            dx_ln2, dg2, db2 = layernorm_backward(dh2, lc["ln2"])
            grads[pre + "ln2_g"], grads[pre + "ln2_b"] = dg2, db2
            dx = dx + dx_ln2

            dattn = dx
            grads[pre + "wo"] = lc["O"].reshape(-1, cfg.d_model).T @ dattn.reshape(-1, cfg.d_model)
            grads[pre + "bo"] = np.sum(dattn, axis=(0, 1))
            dO = dattn @ p[pre + "wo"].T
            dOh = dO.reshape(B, T, cfg.n_head, dh).transpose(0, 2, 1, 3)
            P, Qh, Kh, Vh = lc["P"], lc["Qh"], lc["Kh"], lc["Vh"]
            dVh = P.transpose(0, 1, 3, 2) @ dOh
            dP = dOh @ Vh.transpose(0, 1, 3, 2)
            dS = P * (dP - np.sum(dP * P, axis=-1, keepdims=True))
            dQh = dS @ Kh / np.sqrt(dh)
            dKh = dS.transpose(0, 1, 3, 2) @ Qh / np.sqrt(dh)
            dQ = dQh.transpose(0, 2, 1, 3).reshape(B, T, cfg.d_model)
            dK = dKh.transpose(0, 2, 1, 3).reshape(B, T, cfg.d_model)
            dV = dVh.transpose(0, 2, 1, 3).reshape(B, T, cfg.d_model)
            h = lc["h1"].reshape(-1, cfg.d_model)
            grads[pre + "wq"] = h.T @ dQ.reshape(-1, cfg.d_model)
            grads[pre + "wk"] = h.T @ dK.reshape(-1, cfg.d_model)
            grads[pre + "wv"] = h.T @ dV.reshape(-1, cfg.d_model)
            grads[pre + "bq"] = np.sum(dQ, axis=(0, 1))
            grads[pre + "bk"] = np.sum(dK, axis=(0, 1))
            grads[pre + "bv"] = np.sum(dV, axis=(0, 1))
            dh1 = dQ @ p[pre + "wq"].T + dK @ p[pre + "wk"].T + dV @ p[pre + "wv"].T
            dx_ln1, dg1, db1 = layernorm_backward(dh1, lc["ln1"])
            grads[pre + "ln1_g"], grads[pre + "ln1_b"] = dg1, db1
            dx = dx + dx_ln1

        np.add.at(grads["tok_emb"], cache["idx"].ravel(), dx.reshape(-1, cfg.d_model))
        return grads

    # ------------------------------------------------------------- training
    def loss_and_grads(self, batch: np.ndarray):
        """Next-token loss on a (B, T+1) batch; returns (loss, grads)."""
        if batch.ndim == 1:
            batch = batch[None, :]
        inputs, targets = batch[:, :-1], batch[:, 1:]
        logits, cache = self.forward(inputs)
        probs = softmax(logits)
        B, T = targets.shape
        flat_p = probs.reshape(-1, self.cfg.vocab_size)
        flat_t = targets.ravel()
        loss = float(-np.mean(np.log(flat_p[np.arange(len(flat_t)), flat_t] + 1e-12)))
        flat_p[np.arange(len(flat_t)), flat_t] -= 1.0
        dlogits = (flat_p / len(flat_t)).reshape(B, T, self.cfg.vocab_size)
        grads = self.backward(cache, dlogits)
        return loss, grads

    def loss_only(self, idx: np.ndarray) -> float:
        if idx.ndim == 1:
            idx = idx[None, :]
        inputs, targets = idx[:, :-1], idx[:, 1:]
        logits, _ = self.forward(inputs)
        probs = softmax(logits)
        flat_p = probs.reshape(-1, self.cfg.vocab_size)
        flat_t = targets.ravel()
        return float(-np.mean(np.log(flat_p[np.arange(len(flat_t)), flat_t] + 1e-12)))

    # ------------------------------------------------------------- io
    def save(self, path: str) -> None:
        payload = {
            "config": self.cfg.to_dict(),
            "params": {k: v.tolist() for k, v in self.params.items()},
        }
        with open(path, "w") as f:
            json.dump(payload, f)

    @classmethod
    def load(cls, path: str) -> "GPT":
        with open(path) as f:
            payload = json.load(f)
        model = cls(GPTConfig.from_dict(payload["config"]), seed=0)
        model.params = {
            k: np.array(v, dtype=np.float64) for k, v in payload["params"].items()
        }
        return model

    def num_params(self) -> int:
        return int(sum(v.size for v in self.params.values()))
