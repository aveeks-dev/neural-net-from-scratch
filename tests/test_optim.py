"""Check the optimizers against updates worked out by hand."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from nn import SGD, Adam, Parameter  # noqa: E402


def test_adam_first_step_has_size_lr():
    # With bias correction, step one is lr * g/|g| whatever the gradient's scale.
    p = Parameter(np.array([1.0, 1.0, 1.0]))
    p.grad[:] = [1e-4, -3.0, 500.0]
    Adam([p], lr=0.01).step()
    assert np.allclose(p.value, [0.99, 1.01, 0.99], atol=1e-5)


def test_adam_matches_the_written_out_formula():
    rng = np.random.default_rng(1)
    p = Parameter(rng.normal(size=(3, 2)))
    opt = Adam([p], lr=0.02, betas=(0.8, 0.95))
    expected, grads = p.value.copy(), []
    for t in range(1, 8):
        g = rng.normal(size=p.value.shape)
        grads.append(g)
        p.grad[:] = g
        opt.step()
        # The running averages, written as explicit weighted sums over history.
        m = sum(0.2 * 0.8 ** (t - i) * gi for i, gi in enumerate(grads, 1)) / (1 - 0.8**t)
        v = sum(0.05 * 0.95 ** (t - i) * gi**2 for i, gi in enumerate(grads, 1)) / (1 - 0.95**t)
        expected -= 0.02 * m / (np.sqrt(v) + 1e-8)
        assert np.allclose(p.value, expected, rtol=1e-10)


def test_adam_weight_decay_ignores_gradient_scale():
    # Decoupled decay shrinks both weights by the same fraction.
    small, large = Parameter(np.array([2.0])), Parameter(np.array([2.0]))
    small.grad[:], large.grad[:] = 0.001, 1000.0
    for p in (small, large):
        Adam([p], lr=0.1, weight_decay=0.5).step()
    assert np.allclose(small.value, large.value, atol=1e-4)
    assert np.allclose(small.value, 2.0 - 0.1 * 0.5 * 2.0 - 0.1, atol=1e-4)


def test_sgd_momentum_step_approaches_lr_over_one_minus_mu():
    # The learning rate bug from the README, as a test.
    p = Parameter(np.array([0.0]))
    opt = SGD([p], lr=0.1, momentum=0.9)
    p.grad[:] = 1.0
    for _ in range(200):
        before = p.value.copy()
        opt.step()
    assert np.allclose(before - p.value, 0.1 / (1 - 0.9))


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"PASS {name}")
