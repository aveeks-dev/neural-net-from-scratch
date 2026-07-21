"""Container that chains layers and routes the backward pass."""

import numpy as np


class Sequential:
    def __init__(self, *layers):
        self.layers = list(layers)

    def forward(self, x):
        for layer in self.layers:
            x = layer.forward(x)
        return x

    def backward(self, grad):
        for layer in reversed(self.layers):
            grad = layer.backward(grad)
        return grad

    def parameters(self):
        return [p for layer in self.layers for p in layer.parameters()]

    def predict(self, x):
        return np.argmax(self.forward(x), axis=1)

    def __call__(self, x):
        return self.forward(x)
