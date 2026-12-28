"""Loss functions."""

import numpy as np


class SoftmaxCrossEntropy:
    """Softmax followed by cross-entropy, fused into one op.

    Fusing matters: the gradient of the combined operation simplifies to
    (softmax(logits) - onehot(y)) / N, which avoids both the Jacobian of the
    softmax and the numerical blowup of differentiating log(softmax) separately.
    """

    def __init__(self):
        self._probs = None
        self._y = None

    def forward(self, logits, y):
        """logits: (N, C) raw scores. y: (N,) integer class labels."""
        # Subtract the row max before exponentiating so exp() cannot overflow.
        shifted = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(shifted)
        probs = exp / exp.sum(axis=1, keepdims=True)

        self._probs = probs
        self._y = y

        n = logits.shape[0]
        # Take the log on paper, not of a number that may have underflowed to 0.
        log_probs = shifted[np.arange(n), y] - np.log(exp.sum(axis=1))
        return -log_probs.mean()

    def backward(self):
        n = self._probs.shape[0]
        grad = self._probs.copy()
        grad[np.arange(n), self._y] -= 1.0
        return grad / n
