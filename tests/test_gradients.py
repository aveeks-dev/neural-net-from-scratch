"""Verify backprop against numerical differentiation.

This is the real correctness test for a hand-written network: if the analytic
gradients match central-difference estimates, the backward pass implements the
true derivative of the forward pass.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from nn import Linear, ReLU, Sequential, SoftmaxCrossEntropy  # noqa: E402


def numerical_grad(loss_fn, array, eps=1e-5):
    """Central-difference gradient of `loss_fn` w.r.t. an in-place `array`."""
    grad = np.zeros_like(array)
    it = np.nditer(array, flags=["multi_index"])
    while not it.finished:
        idx = it.multi_index
        original = array[idx]

        array[idx] = original + eps
        plus = loss_fn()
        array[idx] = original - eps
        minus = loss_fn()
        array[idx] = original

        grad[idx] = (plus - minus) / (2 * eps)
        it.iternext()
    return grad


def relative_error(a, b):
    return np.max(np.abs(a - b) / np.maximum(1e-8, np.abs(a) + np.abs(b)))


def test_backprop_matches_numerical_gradient():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(8, 5))
    y = rng.integers(0, 3, size=8)

    model = Sequential(
        Linear(5, 7, rng=rng),
        ReLU(),
        Linear(7, 3, rng=rng),
    )
    criterion = SoftmaxCrossEntropy()

    def loss():
        return criterion.forward(model.forward(x), y)

    loss()
    for p in model.parameters():
        p.zero_grad()
    model.backward(criterion.backward())
    analytic = [p.grad.copy() for p in model.parameters()]

    for param, expected in zip(model.parameters(), analytic):
        numeric = numerical_grad(loss, param.value)
        err = relative_error(expected, numeric)
        assert err < 1e-5, f"gradient mismatch, relative error {err:.2e}"


def test_softmax_rows_are_distributions():
    criterion = SoftmaxCrossEntropy()
    logits = np.array([[1.0, 2.0, 3.0], [-50.0, 0.0, 50.0]])
    criterion.forward(logits, np.array([2, 2]))

    assert np.allclose(criterion._probs.sum(axis=1), 1.0)
    assert np.all(np.isfinite(criterion._probs)), "softmax overflowed"


def test_loss_keeps_counting_when_the_model_is_very_wrong():
    criterion = SoftmaxCrossEntropy()
    for gap in (5.0, 30.0, 60.0, 2000.0):
        z = np.array([[gap, 0.0]])
        assert np.isclose(criterion.forward(z, np.array([1])), gap + np.log1p(np.exp(-gap)))


def test_relu_masks_negative_inputs():
    relu = ReLU()
    x = np.array([[-1.0, 0.0, 2.0]])

    assert np.array_equal(relu.forward(x), np.array([[0.0, 0.0, 2.0]]))
    upstream = np.array([[5.0, 5.0, 5.0]])
    assert np.array_equal(relu.backward(upstream), np.array([[0.0, 0.0, 5.0]]))


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"PASS {name}")
    print("\nall tests passed")
