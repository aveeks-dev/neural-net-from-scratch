"""What does a convolution buy you? Train on centered digits, test on shifted ones.

A small CNN and an MLP with a similar number of parameters both learn the digits
set. Then every test image slides one pixel in each direction. Neither model has
ever seen a shifted digit.

    python shift_test.py
"""

import argparse

import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

from nn import Adam, Conv2d, Flatten, Linear, MaxPool2d, ReLU, Sequential, SoftmaxCrossEntropy
from train_digits import accuracy, cosine_lr


def mlp(rng):
    return Sequential(Flatten(), Linear(144, 40, rng=rng), ReLU(), Linear(40, 32, rng=rng), ReLU(), Linear(32, 10, rng=rng))


def cnn(rng):
    return Sequential(
        Conv2d(1, 8, 3, padding=1, rng=rng), ReLU(), MaxPool2d(2),
        Conv2d(8, 16, 3, padding=1, rng=rng), ReLU(), MaxPool2d(2),
        Flatten(), Linear(144, 40, rng=rng), ReLU(), Linear(40, 10, rng=rng),
    )


def load(seed):
    d = load_digits()
    # A two pixel margin, so a shifted digit never falls off the edge.
    x = np.pad(d.images / 16.0, ((0, 0), (2, 2), (2, 2)))[:, None]
    return train_test_split(x, d.target, test_size=0.2, random_state=seed, stratify=d.target)


def train(make, x, y, seed, epochs=25, lr=0.003, batch_size=32):
    rng = np.random.default_rng(seed)
    model, criterion = make(rng), SoftmaxCrossEntropy()
    opt = Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    for epoch in range(1, epochs + 1):
        opt.lr = cosine_lr(lr, epoch, epochs)
        order = rng.permutation(len(x))
        for start in range(0, len(x), batch_size):
            idx = order[start : start + batch_size]
            criterion.forward(model(x[idx]), y[idx])
            opt.zero_grad()
            model.backward(criterion.backward())
            opt.step()
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=5)
    args = parser.parse_args()
    print(f"{'':6}{'params':>8}{'centered':>10}{'1 px':>8}{'2 px':>8}")
    for name, make in (("mlp", mlp), ("cnn", cnn)):
        rows = []
        for seed in range(args.seeds):
            x_train, x_test, y_train, y_test = load(seed)
            model = train(make, x_train, y_train, seed)
            row = [accuracy(model, x_test, y_test)]
            for d in (1, 2):
                moves = [(0, d), (0, -d), (d, 0), (-d, 0)]
                row.append(np.mean([accuracy(model, np.roll(x_test, m, axis=(2, 3)), y_test) for m in moves]))
            rows.append(row)
        size = sum(p.value.size for p in model.parameters())
        print(f"{name:6}{size:>8}" + "".join(f"{v:>{w}.1%}" for v, w in zip(np.mean(rows, axis=0), (10, 8, 8))))


if __name__ == "__main__":
    main()
