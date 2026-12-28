# Neural network from scratch

Neural networks in plain NumPy. The backprop is written by hand rather than
handed off to autograd, which turns out to be a good way to find out whether you
actually understand it. It started as a small feedforward net and now has convolutions
and a transformer.

No PyTorch, no TensorFlow. Every gradient in here is derived explicitly.

## Results

A 64 -> 128 -> 64 -> 10 MLP on sklearn's digits set (1797 images, 8x8 grayscale,
ten classes).

Test accuracy averages 97.2% across 5 seeds, best 98.1%, worst 96.4%. Takes about
a second to train on CPU.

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
python compare_optimizers.py
python init_test.py
python shift_test.py
python induction.py
python -m pytest        # pip install pytest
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
cosine schedule. Rates were swept rather than guessed at. That gets 97.2%.

Worth remembering that with momentum, the number in the config isn't the step size.

## Adam against momentum

`compare_optimizers.py` gives each optimizer five learning rates, picks one on a
validation split, and reads the test set once at the end. Averages over 5 seeds:

| | best rate | test after 1 epoch | test after 20 epochs |
|---|---|---|---|
| SGD + momentum | 0.03 | 92.7% | 97.0% |
| Adam | 0.01 | 94.1% | 97.0% |

They finish in the same place. Adam starts faster and is much harder to misconfigure:
across a 100x range of rates its validation accuracy stays between 93.4% and 97.0%.
SGD goes from 90.9% to 96.5% and back down to 81.7% over its own 100x range.

Weight decay in Adam shrinks the weights directly (AdamW). Adding it to the gradient,
the way SGD does here, would divide it by the gradient's running size and mostly
cancel it for the weights that move the most.

## Starting weights, and what batchnorm forgives

He init is supposed to be the scale that keeps a deep ReLU net alive. `init_test.py`
checks by training ten layers from weights at several multiples of it, with and
without batch normalization. "Signal left" is the size of the last hidden layer's
activations relative to the first, before training. 20 epochs, 5 seeds:

| start | signal left | plain | with batchnorm |
|---|---|---|---|
| 0.25 x He | 0.0000089 | 10.2% | 97.7% |
| 0.5 x He | 0.0023 | 28.6% | 98.1% |
| 0.707 x He | 0.037 | 95.8% | 97.3% |
| He | 0.58 | 96.1% | 96.5% |
| 1.5 x He | 15 | 10.2% | 96.4% |
| 2 x He | 150 | 10.0% | 94.9% |

Ten percent is guessing. The plain net only trains in a narrow band around He's scale:
half of it is too quiet and one and a half times is too loud. With batchnorm every start
works, because each layer's input is rescaled before the next one sees it.

The batchnorm gradient check also caught an old bug in the loss. It computed
`log(p + 1e-12)`, so it could never report more than 27.6 however wrong the model was.
Training was fine, since the gradient never used that number.

## What a convolution buys you

`shift_test.py` trains an MLP and a CNN with nearly the same number of parameters on
centered digits, then slides every test image. Neither saw a shifted digit in training.
Averages over 5 seeds:

| | parameters | centered | moved 1 pixel | moved 2 pixels |
|---|---|---|---|---|
| MLP | 7,442 | 97.1% | 45.1% | 12.6% |
| CNN | 7,458 | 98.1% | 64.8% | 26.5% |

On centered digits the CNN barely matters. Move them and it holds up better, but it is
not shift-proof. The convolutions do slide along with the digit.
The linear layer after `Flatten` doesn't: it learned which feature sits in which spot.

The slow part of a convolution's backward pass is spreading each output's gradient over
the patch it came from. Looping over the 9 kernel cells rather than every pixel keeps
that in NumPy. The tests check it against six nested loops and against central
differences, including the gradient with respect to the input image.

## Growing an induction head

`induction.py` trains a two-layer, attention-only transformer on a task built to need
one trick. Each line is a block of random tokens repeated until the line is full:

```
q d x b m k a h q d x b m k a h q d x ...
```

The tokens are random, so the only way to predict one is to find where the current
token appeared before and copy what came next. Blocks are 8 to 18 tokens long and the
length changes from line to line, so "look back exactly 12" fails too.

Accuracy sits at 11% after 100 training steps and 88% after 200. By 300 it is 99.9%.

**It takes two layers.** 600 steps, 5 seeds, scored on fresh lines:

| | parameters | accuracy |
|---|---|---|
| 1 layer, 4 heads | 22,296 | 29.1% to 30.6% |
| 1 layer, 8 heads | 22,296 | 25.7% to 27.7% |
| 1 layer, wider | 45,720 | 31.3% to 33.5% |
| 2 layers, 4 heads | 38,808 | 100% on every seed |

The wide one-layer model is there because "two layers win" could just mean "more
parameters win". It has more parameters and still fails. One layer can find the current
token's earlier copy, but it needs the token *after* that. That takes a second step:
first every position notes which token came before it, then a later layer looks for the
position whose note matches the current token.

**The first layer only takes notes where it has to.** I first averaged layer 0's
attention over the second half of each line and saw only about 3% on the previous
token, which looked like it wasn't doing the first step at all. Split by position, it
puts 41% to 44% there up to position 17, then 2% to 5%. The longest block is 18 tokens, so by then
every token has been seen once and its note already exists.

That is a guess until you break it. Editing layer 0's attention in the trained model,
5 seeds:

| edit to layer 0 | accuracy |
|---|---|
| none | 100% |
| same weights for every line, whatever the tokens | 99.4% to 99.9% |
| uniform over the past | 13.7% to 18.7% |
| can't see the previous token, first 18 positions | 2.5% to 11.3% |
| can't see the previous token, everywhere after | 99.8% to 100% |

The second row says layer 0 runs on position alone. It doesn't care what the tokens are.

The fourth row is worse than useless in an interesting way. The broken model isn't
guessing: 70% to 80% of the time it confidently repeats the current token. Without the
notes, layer 1 lands on the earlier copy itself rather than the token after it.

This is a small version of a known result, not a new one. The idea comes from
[A Mathematical Framework for Transformer Circuits](https://transformer-circuits.pub/2021/framework/index.html).
Limits: one synthetic task, tiny models, and I haven't looked at why the layer 1 heads
split the work the way they do.

```bash
python induction.py            # train, then score and silence each head
python induction.py --compare  # the first table, several minutes
python induction.py --edit     # the second table
```

## Layout

```
nn/
  layers.py     Parameter, Linear, ReLU
  batchnorm.py  BatchNorm
  conv.py       Conv2d, MaxPool2d, Flatten, Dropout
  attention.py  Embedding, LayerNorm, causal self-attention, Residual
  losses.py     softmax + cross entropy, fused
  optim.py      SGD with momentum, Adam
  network.py    Sequential
tests/
  test_gradients.py
  test_optim.py
  test_conv.py
  test_batchnorm.py
  test_attention.py
train_digits.py
compare_optimizers.py
init_test.py
shift_test.py
induction.py
```

## Todo

- try the conv layers on real 28x28 MNIST
