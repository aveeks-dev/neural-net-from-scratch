# Neural Network from Scratch

A feedforward neural network built with nothing but NumPy: layers, backpropagation,
and SGD with momentum all implemented by hand, with correctness verified against
numerical differentiation.

No PyTorch, no TensorFlow, no autograd. Every gradient here is derived and written
out explicitly.

## Results

A 64 → 128 → 64 → 10 MLP on scikit-learn's handwritten digits dataset
(1,797 images, 8×8 grayscale, 10 classes):

| Metric              | Value                       |
| ------------------- | --------------------------- |
| Test accuracy       | **97.22% ± 0.59%** (5 seeds) |
| Best / worst seed   | 98.06% / 96.39%             |
| Training time       | ~1.2 s on CPU               |

## Correctness

Hand-written backprop is easy to get subtly wrong, so the backward pass is checked
against central-difference estimates of the same derivative:

```
grad_numeric[i] = (L(θ + εe_i) − L(θ − εe_i)) / 2ε
```

Every parameter matches its numerical estimate to a relative error below `1e-5`.

```bash
python tests/test_gradients.py
# PASS test_backprop_matches_numerical_gradient
# PASS test_relu_masks_negative_inputs
# PASS test_softmax_rows_are_distributions
```

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python train_digits.py            # train and report accuracy
python tests/test_gradients.py    # verify the gradients
```

The dataset ships inside scikit-learn, so nothing is downloaded at runtime.

## How it works

**Layers** (`nn/layers.py`) — each layer implements `forward(x)` and
`backward(grad)`, where `backward` receives `dL/d(output)` and returns
`dL/d(input)`, stashing parameter gradients along the way. This is the
vector-Jacobian product that autograd frameworks build automatically.

For `Linear`, with `y = xW + b`:

```
dL/dW = xᵀ · dL/dy      dL/db = Σ dL/dy      dL/dx = dL/dy · Wᵀ
```

Weights use **He initialization** (variance `2/fan_in`), which keeps activation
magnitude stable through ReLU stacks instead of halving it at every layer.

**Loss** (`nn/losses.py`) — softmax and cross-entropy are *fused* into one op.
Done separately, you'd need the full softmax Jacobian and `log` of values that can
underflow. Fused, the gradient collapses to `(softmax(logits) − onehot(y)) / N`.
Logits are also shifted by their row max before exponentiating so `exp` cannot
overflow.

**Optimizer** (`nn/optim.py`) — SGD with classical momentum and weight decay.
Gradients accumulate into `Parameter.grad` and are cleared by `zero_grad()`,
mirroring PyTorch's semantics.

## A bug worth writing down

The first working version trained well for ~15 epochs and then fell apart —
test accuracy peaked at 92.5% and decayed to 75.8%, with loss climbing from
0.17 back to 0.52.

The cause was the interaction between learning rate and momentum. With momentum
`μ`, the effective step size is not `lr` but roughly:

```
lr_effective = lr / (1 − μ) = 0.1 / (1 − 0.9) = 1.0
```

A step size of 1.0 was large enough to keep bouncing out of the minimum once the
network got close to it. Two fixes, confirmed by sweeping rather than guessing:

- dropped the base rate to `0.01` → stable, 97.2% test accuracy
- added **cosine annealing**, decaying the rate to 0 over training, so late
  epochs refine the solution instead of overshooting it

The lesson that stuck: when using momentum, the number in the config is not the
step size you're actually taking.

## Project layout

```
nn/
  layers.py     Parameter, Linear, ReLU
  losses.py     fused softmax + cross-entropy
  optim.py      SGD with momentum and weight decay
  network.py    Sequential container
tests/
  test_gradients.py    numerical gradient verification
train_digits.py        training script
```

## Possible next steps

- Dropout and batch normalization
- Adam, to compare convergence against momentum SGD
- Convolutional layers, and a run against full 28×28 MNIST
