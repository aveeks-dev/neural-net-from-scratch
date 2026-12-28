"""Convolution, pooling and dropout, still with hand-written backward passes.

Images are (N, C, H, W).
"""

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from .layers import Layer, Parameter


class Conv2d(Layer):
    """2D cross-correlation with square kernels, stride 1 and zero padding."""

    def __init__(self, in_channels, out_channels, kernel_size, padding=0, rng=None):
        rng = rng if rng is not None else np.random.default_rng()
        k = kernel_size
        fan_in = in_channels * k * k
        self.W = Parameter(rng.normal(0.0, np.sqrt(2.0 / fan_in), size=(out_channels, in_channels, k, k)))
        self.b = Parameter(np.zeros(out_channels))
        self.k = k
        self.padding = padding
        self._windows = None
        self._shape = None

    def forward(self, x):
        p = self.padding
        x = np.pad(x, ((0, 0), (0, 0), (p, p), (p, p)))
        self._shape = x.shape
        # Every k x k patch as a view, no copying: (N, C_in, H', W', k, k).
        self._windows = sliding_window_view(x, (self.k, self.k), axis=(2, 3))
        out = np.tensordot(self._windows, self.W.value, axes=([1, 4, 5], [1, 2, 3]))
        return out.transpose(0, 3, 1, 2) + self.b.value[:, None, None]

    def backward(self, grad):
        # A weight is reused at every position, so its gradient sums over all of
        # them: correlate the input patches with the output gradient.
        self.W.grad += np.tensordot(grad, self._windows, axes=([0, 2, 3], [0, 2, 3]))
        self.b.grad += grad.sum(axis=(0, 2, 3))

        # Going back to the input, each output pixel spreads its gradient over
        # the patch it came from, scaled by the kernel. Loop over the k*k kernel
        # cells, not the pixels: each cell shifts the whole gradient map once.
        dx = np.zeros(self._shape)
        h, w = grad.shape[2:]
        for i in range(self.k):
            for j in range(self.k):
                dx[:, :, i : i + h, j : j + w] += np.tensordot(
                    grad, self.W.value[:, :, i, j], axes=([1], [0])
                ).transpose(0, 3, 1, 2)
        p = self.padding
        return dx[:, :, p : dx.shape[2] - p, p : dx.shape[3] - p]

    def parameters(self):
        return [self.W, self.b]


class MaxPool2d(Layer):
    """Non-overlapping max pooling. Height and width must divide evenly."""

    def __init__(self, size=2):
        self.size = size
        self._mask = None

    def forward(self, x):
        n, c, h, w = x.shape
        s = self.size
        if h % s or w % s:
            raise ValueError(f"cannot pool {h}x{w} into {s}x{s} blocks")
        blocks = x.reshape(n, c, h // s, s, w // s, s)
        out = blocks.max(axis=(3, 5), keepdims=True)
        # On a tie the winners share the gradient, so it is not counted twice.
        mask = blocks == out
        self._mask = mask / mask.sum(axis=(3, 5), keepdims=True)
        return out[:, :, :, 0, :, 0]

    def backward(self, grad):
        spread = self._mask * grad[:, :, :, None, :, None]
        n, c, h, s, w, _ = spread.shape
        return spread.reshape(n, c, h * s, w * s)


class Flatten(Layer):
    def __init__(self):
        self._shape = None

    def forward(self, x):
        self._shape = x.shape
        return x.reshape(len(x), -1)

    def backward(self, grad):
        return grad.reshape(self._shape)


class Dropout(Layer):
    """Zero a random fraction of activations while training.

    Survivors are scaled up by 1/(1-p), so the expected activation matches
    evaluation, where nothing is dropped.
    """

    def __init__(self, p=0.5, rng=None):
        self.p = p
        self.rng = rng if rng is not None else np.random.default_rng()
        self.training = True
        self._mask = None

    def forward(self, x):
        if not self.training or self.p == 0:
            self._mask = None
            return x
        self._mask = (self.rng.random(x.shape) >= self.p) / (1 - self.p)
        return x * self._mask

    def backward(self, grad):
        return grad if self._mask is None else grad * self._mask
