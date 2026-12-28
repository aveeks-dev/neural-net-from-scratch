"""The parts of a transformer, with the backward passes worked out by hand.

Sequences are (N, T, D): batch, position, feature.
"""

import numpy as np

from .layers import Layer, Parameter


class Embedding(Layer):
    """Token embedding plus a learned embedding for each position."""

    def __init__(self, vocab, max_len, dim, rng=None):
        rng = rng if rng is not None else np.random.default_rng()
        self.tokens = Parameter(rng.normal(0.0, 0.1, size=(vocab, dim)))
        self.positions = Parameter(rng.normal(0.0, 0.1, size=(max_len, dim)))
        self._ids = None

    def forward(self, ids):
        self._ids = ids
        return self.tokens.value[ids] + self.positions.value[: ids.shape[1]]

    def backward(self, grad):
        # A token can appear many times, so its row collects every gradient.
        # Plain `grad[ids] += g` would keep only the last one.
        np.add.at(self.tokens.grad, self._ids, grad)
        self.positions.grad[: grad.shape[1]] += grad.sum(axis=0)
        return None  # token ids have no gradient

    def parameters(self):
        return [self.tokens, self.positions]


class LayerNorm(Layer):
    """Give every position zero mean and unit variance, then rescale."""

    def __init__(self, dim, eps=1e-5):
        self.scale = Parameter(np.ones(dim))
        self.shift = Parameter(np.zeros(dim))
        self.eps = eps

    def forward(self, x):
        centered = x - x.mean(axis=-1, keepdims=True)
        self._std = np.sqrt((centered**2).mean(axis=-1, keepdims=True) + self.eps)
        self._z = centered / self._std
        return self._z * self.scale.value + self.shift.value

    def backward(self, grad):
        axes = tuple(range(grad.ndim - 1))
        self.scale.grad += (grad * self._z).sum(axis=axes)
        self.shift.grad += grad.sum(axis=axes)
        # Moving x along the all-ones direction, or along z itself, changes
        # nothing about the output, so both components are projected out.
        g = grad * self.scale.value
        g = g - g.mean(axis=-1, keepdims=True) - self._z * (g * self._z).mean(axis=-1, keepdims=True)
        return g / self._std

    def parameters(self):
        return [self.scale, self.shift]


class CausalSelfAttention(Layer):
    """Multi-head attention where a position can only look at itself and back.

    With S = QK^T / sqrt(d) and A = softmax(S), the output is A V. Going back:

        dL/dV = A^T G
        dL/dA = G V^T
        dL/dS = A * (dL/dA - sum over the row of A * dL/dA)
        dL/dQ = dL/dS K / sqrt(d)
        dL/dK = dL/dS^T Q / sqrt(d)

    The third line is the softmax Jacobian applied without ever building it.
    """

    def __init__(self, dim, heads, rng=None):
        if dim % heads:
            raise ValueError(f"{dim} features do not split into {heads} heads")
        rng = rng if rng is not None else np.random.default_rng()
        self.heads = heads
        self.Q, self.K, self.V, self.O = (
            Parameter(rng.normal(0.0, dim**-0.5, size=(dim, dim))) for _ in range(4)
        )
        self.pattern = None  # (N, heads, T, T): who looked at whom
        # For experiments on a trained model:
        self.off = ()  # heads to silence
        self.override = None  # attention weights to use instead of computed ones

    def _split(self, x):
        n, t, d = x.shape
        return x.reshape(n, t, self.heads, d // self.heads).transpose(0, 2, 1, 3)

    def _join(self, x):
        n, h, t, d = x.shape
        return x.transpose(0, 2, 1, 3).reshape(n, t, h * d)

    def forward(self, x):
        self._x = x
        t = x.shape[1]
        self._q, self._k, self._v = (self._split(x @ p.value) for p in (self.Q, self.K, self.V))
        self._root = np.sqrt(self._q.shape[-1])
        scores = self._q @ self._k.transpose(0, 1, 3, 2) / self._root
        scores = np.where(np.tri(t, dtype=bool), scores, -np.inf)
        scores -= scores.max(axis=-1, keepdims=True)
        weights = np.exp(scores)
        self.pattern = weights / weights.sum(axis=-1, keepdims=True)
        if self.override is not None:
            self.pattern = np.broadcast_to(self.override, self.pattern.shape)
        z = self.pattern @ self._v
        if len(self.off):
            z[:, list(self.off)] = 0.0
        self._z = self._join(z)
        return self._z @ self.O.value

    def backward(self, grad):
        flat = lambda a: a.reshape(-1, a.shape[-1])  # noqa: E731
        self.O.grad += flat(self._z).T @ flat(grad)
        g = self._split(grad @ self.O.value.T)
        if len(self.off):
            g[:, list(self.off)] = 0.0

        a = self.pattern
        dv = a.transpose(0, 1, 3, 2) @ g
        da = g @ self._v.transpose(0, 1, 3, 2)
        # Masked positions have a = 0, so the future gets no gradient for free.
        ds = a * (da - (a * da).sum(axis=-1, keepdims=True)) / self._root
        dq = ds @ self._k
        dk = ds.transpose(0, 1, 3, 2) @ self._q

        dx = np.zeros_like(self._x)
        for p, d in ((self.Q, dq), (self.K, dk), (self.V, dv)):
            d = self._join(d)
            p.grad += flat(self._x).T @ flat(d)
            dx += d @ p.value.T
        return dx

    def parameters(self):
        return [self.Q, self.K, self.V, self.O]


class Residual(Layer):
    """x + f(x). The gradient splits: one copy goes through f, one goes around."""

    def __init__(self, *layers):
        self.layers = list(layers)

    def forward(self, x):
        out = x
        for layer in self.layers:
            out = layer.forward(out)
        return x + out

    def backward(self, grad):
        inner = grad
        for layer in reversed(self.layers):
            inner = layer.backward(inner)
        return grad + inner

    def parameters(self):
        return [p for layer in self.layers for p in layer.parameters()]
