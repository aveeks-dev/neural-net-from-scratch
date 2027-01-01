"""Train the from-scratch network on scikit-learn's handwritten digits set.

The dataset ships with scikit-learn (1797 samples of 8x8 grayscale digits), so
this script runs offline with no download step.

    python train_digits.py
"""

import argparse
import math

import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

from nn import Linear, ReLU, Sequential, SGD, SoftmaxCrossEntropy


def normalization(training):
    """Ignore features that never varied during training, including at inference."""
    std = training.std(axis=0)
    scale = np.divide(1, std + 1e-8, out=np.zeros_like(std), where=std > 0)
    return training.mean(axis=0), scale


def load_data(seed):
    digits = load_digits()
    x_train, x_test, y_train, y_test = train_test_split(
        digits.data,
        digits.target,
        test_size=0.2,
        random_state=seed,
        stratify=digits.target,
    )

    # Standardize with training statistics only, so no test information leaks
    # into the preprocessing step.
    mean, scale = normalization(x_train)
    return (x_train - mean) * scale, (x_test - mean) * scale, y_train, y_test


def accuracy(model, x, y):
    return float((model.predict(x) == y).mean())


def cosine_lr(base_lr, epoch, epochs):
    """Anneal the learning rate from `base_lr` to 0 over training.

    Momentum multiplies the effective step by 1/(1-mu), so a rate that trains
    well early is large enough to bounce out of the minimum late. Decaying it
    keeps the final epochs from undoing the progress of the earlier ones.
    """
    return base_lr * 0.5 * (1.0 + math.cos(math.pi * (epoch - 1) / epochs))


def train(epochs=40, batch_size=32, lr=0.01, seed=0, *, split_seed=None, order_seed=None, verbose=True):
    rng = np.random.default_rng(seed)
    x_train, x_test, y_train, y_test = load_data(seed if split_seed is None else split_seed)

    model = Sequential(
        Linear(x_train.shape[1], 128, rng=rng),
        ReLU(),
        Linear(128, 64, rng=rng),
        ReLU(),
        Linear(64, 10, rng=rng),
    )
    criterion = SoftmaxCrossEntropy()
    optimizer = SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=1e-4)

    shuffle = rng if order_seed is None else np.random.default_rng(order_seed)
    n = x_train.shape[0]
    for epoch in range(1, epochs + 1):
        optimizer.lr = cosine_lr(lr, epoch, epochs)
        order = shuffle.permutation(n)
        epoch_loss = 0.0
        batches = 0

        for start in range(0, n, batch_size):
            idx = order[start : start + batch_size]
            xb, yb = x_train[idx], y_train[idx]

            loss = criterion.forward(model.forward(xb), yb)
            optimizer.zero_grad()
            model.backward(criterion.backward())
            optimizer.step()

            epoch_loss += loss
            batches += 1

        if verbose and (epoch % 5 == 0 or epoch == 1):
            print(
                f"epoch {epoch:3d} | loss {epoch_loss / batches:.4f} "
                f"| train {accuracy(model, x_train, y_train):.4f} "
                f"| test {accuracy(model, x_test, y_test):.4f}"
            )

    return model, x_train, y_train, x_test, y_test


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    model, x_train, y_train, x_test, y_test = train(
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        seed=args.seed,
    )

    print(
        f"\nfinal | train {accuracy(model, x_train, y_train):.4f} "
        f"| test {accuracy(model, x_test, y_test):.4f}"
    )


if __name__ == "__main__":
    main()
