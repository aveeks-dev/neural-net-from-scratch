"""Check the transformer parts against loops and numerical gradients."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from nn import CausalSelfAttention, Embedding, LayerNorm, Linear, ReLU, Residual, Sequential, SoftmaxCrossEntropy  # noqa: E402
from tests.test_gradients import numerical_grad  # noqa: E402


def test_attention_matches_loops():
    rng = np.random.default_rng(0)
    att = CausalSelfAttention(6, 2, rng=rng)
    x = rng.normal(size=(2, 4, 6))
    q, k, v = (x @ p.value for p in (att.Q, att.K, att.V))
    z = np.zeros_like(x)
    for n in range(2):
        for h in range(2):
            part = slice(h * 3, h * 3 + 3)
            for t in range(4):
                s = np.array([q[n, t, part] @ k[n, u, part] / np.sqrt(3) for u in range(t + 1)])
                w = np.exp(s) / np.exp(s).sum()
                z[n, t, part] = sum(w[u] * v[n, u, part] for u in range(t + 1))
    assert np.allclose(att(x), z @ att.O.value)


def test_the_future_cannot_leak_backwards():
    rng = np.random.default_rng(1)
    att = CausalSelfAttention(8, 2, rng=rng)
    x = rng.normal(size=(1, 6, 8))
    before = att(x).copy()
    x[:, 4:] = rng.normal(size=(1, 2, 8)) * 100
    after = att(x)
    assert np.allclose(before[:, :4], after[:, :4])
    assert not np.allclose(before[:, 4:], after[:, 4:])


def test_whole_transformer_gradients():
    rng = np.random.default_rng(2)
    ids = np.array([[0, 3, 3, 1], [2, 0, 4, 4]])  # repeats, to exercise the embedding
    y = rng.integers(0, 5, size=8)
    model = Sequential(
        Embedding(5, 6, 8, rng=rng),
        Residual(LayerNorm(8), CausalSelfAttention(8, 2, rng=rng)),
        Residual(LayerNorm(8), Linear(8, 12, rng=rng), ReLU(), Linear(12, 8, rng=rng)),
        Residual(LayerNorm(8), CausalSelfAttention(8, 4, rng=rng)),
        LayerNorm(8), Linear(8, 5, rng=rng),
    )
    criterion = SoftmaxCrossEntropy()

    def loss():
        return criterion.forward(model(ids).reshape(-1, 5), y)

    loss()
    model.backward(criterion.backward().reshape(2, 4, 5))
    for p in model.parameters():
        numeric = numerical_grad(loss, p.value)
        # An absolute floor: some gradients are exactly zero (unused rows).
        assert np.abs(p.grad - numeric).max() < 1e-8 + 1e-5 * np.abs(numeric).max()


def test_silenced_heads_pass_nothing_either_way():
    rng = np.random.default_rng(3)
    att = CausalSelfAttention(8, 2, rng=rng)
    x = rng.normal(size=(1, 5, 8))
    att.off = (0, 1)
    assert np.allclose(att(x), 0.0)
    assert np.allclose(att.backward(np.ones_like(x)), 0.0)


def test_override_replaces_the_pattern():
    rng = np.random.default_rng(4)
    att = CausalSelfAttention(6, 2, rng=rng)
    x = rng.normal(size=(2, 5, 6))
    normal = att(x)
    att.override = att.pattern.copy()
    assert np.allclose(att(x), normal)
    att.override = np.eye(5)  # everyone looks only at themselves
    assert np.allclose(att(x), x @ att.V.value @ att.O.value)


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"PASS {name}")
