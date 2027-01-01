# Neural network from scratch

A feedforward net in plain NumPy. The backprop is written by hand rather than
handed off to autograd, which turns out to be a good way to find out whether you
actually understand it.

No PyTorch, no TensorFlow. Every gradient in here is derived explicitly.

## Results

[Inspect image 899 in the browser](https://aveeks-dev.github.io/website/digit-lab/#case=899&group=1). All five networks misread this 8. The nearest-centroid baseline got it right. Try changing a single pixel to see how the first model responds.

I trained a 64 → 128 → 64 → 10 network for 40 epochs on 1,437 digits. I fixed the stratified split (seed 0) and minibatch order (seed 19), varying only weight initialization (seeds 0–4).

| Model | Correct out of 360 | Accuracy |
| --- | --- | --- |
| Nearest training class mean, Euclidean distance on raw pixels | 324 | 90.00% |
| Five networks | 351, 350, 349, 350, 350 | 97.22% mean, 96.94–97.50% range |

All five got 341 images right. Predictions differed on 16 images. All five missed six images, including three where they disagreed about the wrong answer. This measures sensitivity to initialization on one split. I explored learning rates on this dataset, so these are exploratory results.

Run `python compare_runs.py cases.json` for the controlled comparison. Running `train_digits.py` alone also varies the split and training order. Pixels with zero variance in training are ignored in both Python and the browser.

Data from [Optical Recognition of Handwritten Digits](https://doi.org/10.24432/C50P49) by E. Alpaydin and C. Kaynak via scikit-learn ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). The export includes selected test images converted to JSON.

## Does the backprop actually work

It's easy to write a backward pass that looks correct and isn't, so the tests check
every parameter's gradient against a central difference:

```
(L(w + eps) - L(w - eps)) / 2*eps
```

Everything agrees to under 1e-5 relative error.

```
$ python tests/test_gradients.py
PASS test_backprop_matches_numerical_gradient
PASS test_relu_masks_negative_inputs
PASS test_softmax_rows_are_distributions
```

## Running it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python train_digits.py
python tests/test_gradients.py
```

The digits data ships inside sklearn, so there's no download step.

## Implementation notes

Every layer has a `forward(x)` and a `backward(grad)`. Backward takes dL/d(output),
returns dL/d(input), and stashes parameter gradients on the way through. For a
linear layer, y = xW + b:

```
dL/dW = x.T @ dL/dy
dL/db = dL/dy summed over the batch
dL/dx = dL/dy @ W.T
```

Weights use He init, variance 2/fan_in. With ReLU in between, a plain Gaussian init
loses roughly half the signal magnitude at every layer, so anything deep starts out
mostly dead.

Softmax and cross entropy are one operation instead of two. Kept separate you need
the full softmax Jacobian, plus you end up taking log of numbers small enough to
underflow. Fused, the whole gradient is just `(probs - onehot) / N`. Logits also get
shifted by their row max before `exp` so nothing overflows.

The optimizer is SGD with momentum and weight decay. Gradients accumulate into
`Parameter.grad` and `zero_grad()` clears them, same as PyTorch does it.

## The learning rate bug

The first working version trained well for about 15 epochs and then came apart. Test
accuracy peaked around 92.5% and slid to 75.8%, with loss climbing back up from 0.17
to 0.52.

The learning rate was set to 0.1, but momentum was 0.9, and momentum means the step
you're actually taking is closer to

```
lr / (1 - momentum) = 0.1 / 0.1 = 1.0
```

That's fine while the weights are far from a minimum and useless once they're near
one, which is exactly the shape of the failure: good early, worse and worse later.

Fix was dropping the base rate to 0.01 and annealing it to zero over training with a
cosine schedule. Rates were swept rather than guessed at.

Worth remembering that with momentum, the number in the config isn't the step size.

## Layout

```
nn/
  layers.py     Parameter, Linear, ReLU
  losses.py     softmax + cross entropy, fused
  optim.py      SGD, momentum, weight decay
  network.py    Sequential
tests/
  test_gradients.py
  test_comparison.py
train_digits.py
compare_runs.py
```

## Todo

- dropout and batchnorm
- Adam, to compare convergence against momentum SGD
- conv layers, then try it on real 28x28 MNIST
