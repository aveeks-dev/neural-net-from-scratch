"""Check the convolution layers against loops and numerical gradients."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from nn import Conv2d, Dropout, Flatten, Linear, MaxPool2d, ReLU, Sequential, SoftmaxCrossEntropy  # noqa: E402
from tests.test_gradients import numerical_grad, relative_error  # noqa: E402


def test_conv_matches_the_six_nested_loops():
    rng = np.random.default_rng(0)
    conv = Conv2d(2, 3, 3, padding=1, rng=rng)
    x = rng.normal(size=(2, 2, 5, 4))
    padded = np.pad(x, ((0, 0), (0, 0), (1, 1), (1, 1)))
    slow = np.zeros((2, 3, 5, 4))
    for n in range(2):
        for c in range(3):
            for i in range(5):
                for j in range(4):
                    patch = padded[n, :, i : i + 3, j : j + 3]
                    slow[n, c, i, j] = (patch * conv.W.value[c]).sum() + conv.b.value[c]
    assert np.allclose(conv(x), slow)


def test_conv_network_gradients_including_the_input():
    rng = np.random.default_rng(3)
    x, y = rng.normal(size=(3, 2, 6, 6)), np.array([0, 2, 1])
    model = Sequential(
        Conv2d(2, 3, 3, padding=1, rng=rng), ReLU(), MaxPool2d(2),
        Conv2d(3, 2, 2, rng=rng), Flatten(), Linear(8, 3, rng=rng),
    )
    criterion = SoftmaxCrossEntropy()

    def loss():
        return criterion.forward(model(x), y)

    loss()
    dx = model.backward(criterion.backward())
    for p in model.parameters():
        assert relative_error(p.grad, numerical_grad(loss, p.value)) < 1e-5
    assert np.allclose(dx, numerical_grad(loss, x), atol=1e-8)


def test_pool_ties_share_the_gradient():
    pool = MaxPool2d(2)
    pool(np.array([[[[1.0, 1.0], [0.0, 1.0]]]]))
    grad = pool.backward(np.array([[[[3.0]]]]))
    assert np.allclose(grad, [[[[1.0, 1.0], [0.0, 1.0]]]])


def test_dropout_keeps_the_mean_and_switches_off():
    drop = Dropout(0.3, rng=np.random.default_rng(0))
    x = np.ones((400, 400))
    out = drop(x)
    assert abs(out.mean() - 1.0) < 0.01
    assert abs((out == 0).mean() - 0.3) < 0.01
    assert np.array_equal(drop.backward(x), out)  # same mask both ways
    model = Sequential(drop)
    model.predict(x)
    assert drop.training, "predict must restore training mode"
    model.train(False)
    assert np.array_equal(model(x), x)


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"PASS {name}")
