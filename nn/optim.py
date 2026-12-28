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


class Adam:
    """Adam with bias correction and decoupled weight decay (AdamW).

    Each weight gets its own step size: the running mean of its gradient divided
    by the running root-mean-square. Both averages start at zero, so for the
    first few steps they are far too small. Dividing by (1 - beta^t) undoes that.
    """

    def __init__(self, parameters, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0):
        self.parameters = list(parameters)
        self.lr = lr
        self.betas = betas
        self.eps = eps
        self.weight_decay = weight_decay
        self.t = 0
        self._m = [np.zeros_like(p.value) for p in self.parameters]
        self._v = [np.zeros_like(p.value) for p in self.parameters]

    def zero_grad(self):
        for p in self.parameters:
            p.zero_grad()

    def step(self):
        self.t += 1
        b1, b2 = self.betas
        for p, m, v in zip(self.parameters, self._m, self._v):
            m *= b1
            m += (1 - b1) * p.grad
            v *= b2
            v += (1 - b2) * p.grad**2
            m_hat = m / (1 - b1**self.t)
            v_hat = v / (1 - b2**self.t)
            # Decay the weight directly. Adding it to the gradient, as SGD does,
            # would divide it by sqrt(v) and barely shrink the busiest weights.
            if self.weight_decay:
                p.value -= self.lr * self.weight_decay * p.value
            p.value -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)
