"""How much does the starting size of the weights matter, and does batchnorm fix it?

A ten-layer net on the digits set. Every weight matrix starts at the He scale
times some factor, with and without batch normalization.

    python init_test.py
"""

import argparse

import numpy as np

from nn import SGD, BatchNorm, Linear, ReLU, Sequential, SoftmaxCrossEntropy
from train_digits import accuracy, cosine_lr, load_data

DEPTH, WIDTH = 10, 64


def build(factor, norm, rng):
    layers = []
    for _ in range(DEPTH - 1):
        layers.append(Linear(WIDTH, WIDTH, rng=rng))
        layers[-1].W.value *= factor
        if norm:
            layers.append(BatchNorm(WIDTH))
        layers.append(ReLU())
    layers.append(Linear(WIDTH, 10, rng=rng))
    layers[-1].W.value *= factor
    return Sequential(*layers)


def signal(model, x):
    """Typical activation size after each ReLU, before any training."""
    sizes = []
    for layer in model.layers:
        x = layer(x)
        if isinstance(layer, ReLU):
            sizes.append(float(np.sqrt((x**2).mean())))
    return sizes


def train(factor, norm, seed, epochs, lr=0.01, batch_size=32):
    rng = np.random.default_rng(seed)
    x_train, x_test, y_train, y_test = load_data(seed)
    model, criterion = build(factor, norm, rng), SoftmaxCrossEntropy()
    opt = SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=1e-4)
    for epoch in range(1, epochs + 1):
        opt.lr = cosine_lr(lr, epoch, epochs)
        order = rng.permutation(len(x_train))
        for start in range(0, len(order) - batch_size + 1, batch_size):
            idx = order[start : start + batch_size]
            criterion.forward(model(x_train[idx]), y_train[idx])
            opt.zero_grad()
            model.backward(criterion.backward())
            opt.step()
    return accuracy(model, x_test, y_test)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--seeds", type=int, default=5)
    args = parser.parse_args()
    x = load_data(0)[0]
    print(f"{'start':>10}  {'signal left':>11}  {'plain':>22}  {'batchnorm':>22}")
    for factor in (0.25, 0.5, 0.707, 1.0, 1.5, 2.0):
        s = signal(build(factor, False, np.random.default_rng(0)), x)
        cells = []
        for norm in (False, True):
            with np.errstate(all="ignore"):
                got = [train(factor, norm, seed, args.epochs) for seed in range(args.seeds)]
            cells.append(f"{np.mean(got):6.1%} ({min(got):.1%}-{max(got):.1%})")
        print(f"{factor:>6} He  {s[-1] / s[0]:>11.2g}  {cells[0]:>22}  {cells[1]:>22}", flush=True)


if __name__ == "__main__":
    main()
