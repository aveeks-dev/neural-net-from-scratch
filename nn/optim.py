"""Optimizers."""

import numpy as np


class SGD:
    """Stochastic gradient descent with classical momentum and weight decay."""

    def __init__(self, parameters, lr=0.1, momentum=0.9, weight_decay=0.0):
        self.parameters = list(parameters)
        self.lr = lr
        self.momentum = momentum
        self.weight_decay = weight_decay
        self._velocity = [np.zeros_like(p.value) for p in self.parameters]

    def zero_grad(self):
        for p in self.parameters:
            p.zero_grad()

    def step(self):
        for i, p in enumerate(self.parameters):
            grad = p.grad
            if self.weight_decay:
                grad = grad + self.weight_decay * p.value
            # v <- mu*v - lr*g ; theta <- theta + v
            self._velocity[i] = self.momentum * self._velocity[i] - self.lr * grad
            p.value += self._velocity[i]
