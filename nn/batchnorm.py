"""Batch normalization, with the backward pass through the batch statistics."""

import numpy as np

from .layers import Layer, Parameter


class BatchNorm(Layer):
    """Standardize each feature over the batch, then rescale it.

    In training the mean and variance come from the batch, so every example's
    output depends on every other example, and the gradient has to go through
    both. In evaluation, running averages are used, so one prediction does not
    depend on what else is in the batch.
    """

    def __init__(self, features, momentum=0.9, eps=1e-5):
        self.scale = Parameter(np.ones(features))
        self.shift = Parameter(np.zeros(features))
        self.momentum = momentum
        self.eps = eps
        self.training = True
        self.running_mean = np.zeros(features)
        self.running_var = np.ones(features)

    def forward(self, x):
        if self.training:
            mean, var = x.mean(axis=0), x.var(axis=0)
            m = self.momentum
            self.running_mean = m * self.running_mean + (1 - m) * mean
            self.running_var = m * self.running_var + (1 - m) * var
        else:
            mean, var = self.running_mean, self.running_var
        self._batch = self.training
        self._std = np.sqrt(var + self.eps)
        self._z = (x - mean) / self._std
        return self._z * self.scale.value + self.shift.value

    def backward(self, grad):
        self.scale.grad += (grad * self._z).sum(axis=0)
        self.shift.grad += grad.sum(axis=0)
        g = grad * self.scale.value
        if self._batch:
            # Shifting or stretching a whole column changes nothing about the
            # output, so those two directions are removed from its gradient.
            g = g - g.mean(axis=0) - self._z * (g * self._z).mean(axis=0)
        return g / self._std

    def parameters(self):
        return [self.scale, self.shift]
