"""Layers and parameters for the from-scratch autograd-free network.

Gradients are accumulated into `Parameter.grad` during the backward pass, in the
same style as PyTorch, which is why the optimizer must call `zero_grad()`
between steps.
"""

import numpy as np


class Parameter:
    """A trainable tensor paired with its accumulated gradient."""

    def __init__(self, value):
        self.value = value
        self.grad = np.zeros_like(value)

    def zero_grad(self):
        self.grad.fill(0.0)


class Layer:
    """Base class: a forward map plus the vector-Jacobian product for it."""

    def forward(self, x):
        raise NotImplementedError

    def backward(self, grad):
        """Given dL/d(output), return dL/d(input) and stash parameter grads."""
        raise NotImplementedError

    def parameters(self):
        return []

    def __call__(self, x):
        return self.forward(x)


class Linear(Layer):
    """Fully connected layer: y = xW + b."""

    def __init__(self, in_features, out_features, rng=None):
        rng = rng if rng is not None else np.random.default_rng()
        # He initialization: variance 2/fan_in keeps activation scale stable
        # through ReLU stacks, which otherwise shrink signal by ~half per layer.
        scale = np.sqrt(2.0 / in_features)
        self.W = Parameter(rng.normal(0.0, scale, size=(in_features, out_features)))
        self.b = Parameter(np.zeros(out_features))
        self._x = None

    def forward(self, x):
        self._x = x
        return x @ self.W.value + self.b.value

    def backward(self, grad):
        # Leading axes (batch, or batch and position) are all just examples.
        flat = grad.reshape(-1, grad.shape[-1])
        self.W.grad += self._x.reshape(-1, self._x.shape[-1]).T @ flat
        self.b.grad += flat.sum(axis=0)
        return grad @ self.W.value.T

    def parameters(self):
        return [self.W, self.b]


class ReLU(Layer):
    """Elementwise max(0, x)."""

    def __init__(self):
        self._mask = None

    def forward(self, x):
        self._mask = x > 0
        return x * self._mask

    def backward(self, grad):
        return grad * self._mask
