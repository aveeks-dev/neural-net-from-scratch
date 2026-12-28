"""SGD with momentum against Adam on the digits set.

A comparison like this is easy to rig by tuning one side harder. Both get the
same number of learning rates to try, the rate is picked on a validation split
carved out of the training data, and the test set is only read at the end.

    python compare_optimizers.py
"""

import argparse

import numpy as np
from sklearn.model_selection import train_test_split

from nn import SGD, Adam, Linear, ReLU, Sequential, SoftmaxCrossEntropy
from train_digits import accuracy, cosine_lr, load_data

RATES = {
    "sgd": [0.001, 0.003, 0.01, 0.03, 0.1],
    "adam": [0.0003, 0.001, 0.003, 0.01, 0.03],
}
MAKE = {
    "sgd": lambda ps, lr: SGD(ps, lr=lr, momentum=0.9, weight_decay=1e-4),
    "adam": lambda ps, lr: Adam(ps, lr=lr, weight_decay=1e-4),
}


def run(name, lr, seed, x, y, x_eval, y_eval, epochs, batch_size=32):
    """Train once. Returns accuracy on the evaluation set after every epoch."""
    rng = np.random.default_rng(seed)
    model = Sequential(
        Linear(64, 128, rng=rng), ReLU(), Linear(128, 64, rng=rng), ReLU(), Linear(64, 10, rng=rng)
    )
    criterion, opt = SoftmaxCrossEntropy(), MAKE[name](model.parameters(), lr)
    curve = []
    for epoch in range(1, epochs + 1):
        opt.lr = cosine_lr(lr, epoch, epochs)
        order = rng.permutation(len(x))
        for start in range(0, len(x), batch_size):
            idx = order[start : start + batch_size]
            criterion.forward(model.forward(x[idx]), y[idx])
            opt.zero_grad()
            model.backward(criterion.backward())
            opt.step()
        curve.append(accuracy(model, x_eval, y_eval))
    return curve


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--seeds", type=int, default=5)
    args = parser.parse_args()

    for name, rates in RATES.items():
        validation = {lr: [] for lr in rates}
        splits = []
        for seed in range(args.seeds):
            x_train, x_test, y_train, y_test = load_data(seed)
            x_fit, x_val, y_fit, y_val = train_test_split(
                x_train, y_train, test_size=0.2, random_state=seed, stratify=y_train
            )
            splits.append((x_train, y_train, x_test, y_test))
            for lr in rates:
                validation[lr].append(run(name, lr, seed, x_fit, y_fit, x_val, y_val, args.epochs)[-1])

        print(f"\n{name}")
        for lr in rates:
            print(f"  lr {lr:<7} validation {np.mean(validation[lr]):.4f}")
        best = max(rates, key=lambda lr: np.mean(validation[lr]))

        curves = np.array(
            [run(name, best, seed, *split, args.epochs) for seed, split in enumerate(splits)]
        )
        final = curves[:, -1]
        print(f"  picked lr {best}")
        print(f"  test after 1 epoch  {curves[:, 0].mean():.4f}")
        print(f"  test after {args.epochs} epochs {final.mean():.4f}  (min {final.min():.4f}, max {final.max():.4f})")


if __name__ == "__main__":
    main()
