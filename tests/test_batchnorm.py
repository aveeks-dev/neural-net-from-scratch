"""Check batch normalization, including the gradient through the batch statistics."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from nn import BatchNorm, Linear, ReLU, Sequential, SoftmaxCrossEntropy  # noqa: E402
from tests.test_gradients import numerical_grad  # noqa: E402


def check_gradients(training):
    rng = np.random.default_rng(0)
    x, y = rng.normal(2.0, 3.0, size=(6, 4)), rng.integers(0, 3, size=6)
    norm = BatchNorm(5)
    norm.running_mean, norm.running_var = rng.normal(size=5), rng.uniform(0.5, 2.0, size=5)
    model = Sequential(Linear(4, 5, rng=rng), norm, ReLU(), Linear(5, 3, rng=rng))
    norm.scale.value[:] = rng.uniform(0.5, 2.0, size=5)
    norm.shift.value[:] = rng.normal(size=5)
    model.train(training)
    criterion = SoftmaxCrossEntropy()

    def loss():
        return criterion.forward(model(x), y)

    loss()
    dx = model.backward(criterion.backward())
    for p in model.parameters():
        assert np.allclose(p.grad, numerical_grad(loss, p.value), atol=1e-7)
    assert np.allclose(dx, numerical_grad(loss, x), atol=1e-7)


def test_gradients_in_training():
    check_gradients(True)


def test_gradients_in_evaluation():
    check_gradients(False)


def test_evaluation_does_not_depend_on_the_rest_of_the_batch():
    rng = np.random.default_rng(1)
    norm = BatchNorm(3)
    for _ in range(300):
        norm(rng.normal([1.0, -2.0, 0.0], [1.0, 3.0, 0.5], size=(64, 3)))
    norm.training = False
    x = rng.normal(size=(10, 3))
    assert np.allclose(norm(x)[:1], norm(x[:1]))
    assert np.allclose(norm.running_mean, [1.0, -2.0, 0.0], atol=0.3)
    assert np.allclose(np.sqrt(norm.running_var), [1.0, 3.0, 0.5], rtol=0.1)


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"PASS {name}")
