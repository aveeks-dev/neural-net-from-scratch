"""Grow an induction head, then find it.

Each training sequence is a block of random tokens repeated until the line is
full. The tokens are random, so the only way to predict one is to notice that the
current token appeared earlier and copy whatever came after it. The length of the
block changes from line to line, so "look back exactly 12" does not work either.

    python induction.py            # train the 2-layer model and dissect it
    python induction.py --compare  # one layer against two, several seeds
    python induction.py --edit     # rewrite layer 0's attention and see what breaks
"""

import argparse
import json

import numpy as np

from nn import Adam, CausalSelfAttention, Embedding, LayerNorm, Linear, Residual, Sequential, SoftmaxCrossEntropy

VOCAB, LENGTH = 24, 40
SHORTEST, LONGEST = 8, 18  # block lengths


def batch(rng, n, low=SHORTEST, high=LONGEST):
    """Returns ids (n, LENGTH + 1) and the block length used on each line."""
    period = rng.integers(low, high + 1, size=n)
    blocks = np.stack([rng.permutation(VOCAB)[:high] for _ in range(n)])  # no repeats inside a block
    where = np.arange(LENGTH + 1)[None, :] % period[:, None]
    return np.take_along_axis(blocks, where, axis=1), period


def predictable(period):
    """Positions whose next token has already been seen in context."""
    return np.arange(LENGTH)[None, :] >= period[:, None]


def build(layers, heads, dim, rng):
    blocks = [Residual(LayerNorm(dim), CausalSelfAttention(dim, heads, rng=rng)) for _ in range(layers)]
    return Sequential(Embedding(VOCAB, LENGTH, dim, rng=rng), *blocks, LayerNorm(dim), Linear(dim, VOCAB, rng=rng))


def attention_layers(model):
    return [b.layers[1] for b in model.layers if isinstance(b, Residual)]


def accuracy(model, ids, period):
    guess = model(ids[:, :-1]).argmax(axis=-1)
    return float((guess == ids[:, 1:])[predictable(period)].mean())


def head_scores(model, ids, period):
    """How much each head looks at the previous token, and at the token to copy.

    The previous-token score is measured inside the first copy of the block.
    At position t the answer sits at t - period + 1, just after the last time the
    current token appeared.
    """
    model(ids[:, :-1])
    rows, cols = np.nonzero(predictable(period))
    first = np.arange(1, SHORTEST)  # inside the first copy on every line
    scores = []
    for att in attention_layers(model):
        a = att.pattern
        scores.append({
            "previous": a[:, :, first, first - 1].mean(axis=(0, 2)),
            "induction": a[rows, :, cols, cols - period[rows] + 1].mean(axis=0),
        })
    return scores


def train(layers, heads, dim, steps, seed, lr=0.003, n=64, log=None):
    rng = np.random.default_rng(seed)
    test = batch(np.random.default_rng(10_000), 256)
    model, criterion = build(layers, heads, dim, rng), SoftmaxCrossEntropy()
    opt = Adam(model.parameters(), lr=lr)
    history = []
    for step in range(steps + 1):
        if step % 50 == 0:
            s = head_scores(model, *test)
            history.append({
                "step": step,
                "accuracy": accuracy(model, *test),
                "previous": max(float(x["previous"].max()) for x in s),
                "induction": max(float(x["induction"].max()) for x in s),
            })
            if log:
                log(history[-1])
        opt.lr = lr * min(1.0, (step + 1) / 100)
        ids, period = batch(rng, n)
        mask = predictable(period)
        logits = model(ids[:, :-1])
        criterion.forward(logits[mask], ids[:, 1:][mask])
        grad = np.zeros_like(logits)
        grad[mask] = criterion.backward()
        opt.zero_grad()
        model.backward(grad)
        opt.step()
    return model, history


def edit_layer_zero(model, ids, period):
    """Accuracy after replacing what layer 0 pays attention to."""
    att = attention_layers(model)[0]
    model(ids[:, :-1])
    real = att.pattern.copy()

    def forget_previous(positions):
        a = real.copy()
        a[:, :, positions, positions - 1] = 0.0
        return a / a.sum(axis=-1, keepdims=True)

    # The first copy of the block always ends by position LONGEST - 1.
    early, late = np.arange(1, LONGEST), np.arange(LONGEST, LENGTH)
    edits = {
        "unchanged": real,
        # The same weights for every line, so they cannot depend on the tokens.
        "average over lines": real.mean(axis=0, keepdims=True),
        "uniform over the past": np.tri(LENGTH) / np.tri(LENGTH).sum(axis=1, keepdims=True),
        "no previous token, early": forget_previous(early),
        "no previous token, late": forget_previous(late),
    }
    result = {}
    for name, pattern in edits.items():
        att.override = pattern
        result[name] = accuracy(model, ids, period)
    att.override = forget_previous(early)
    guess = model(ids[:, :-1]).argmax(axis=-1)
    result["early: repeats itself"] = float((guess == ids[:, :-1])[predictable(period)].mean())
    att.override = None
    result["weight on previous, early"] = float(real[:, :, early, early - 1].mean())
    result["weight on previous, late"] = float(real[:, :, late, late - 1].mean())
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--compare", action="store_true")
    parser.add_argument("--edit", action="store_true")
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--save", help="write the training history and head scores as JSON")
    args = parser.parse_args()
    fresh = batch(np.random.default_rng(20_000), 1000)

    if args.compare:
        # The wide one-layer model is there so that size cannot explain the gap.
        for layers, heads, dim in ((1, 4, 64), (1, 8, 64), (1, 4, 96), (2, 4, 64)):
            got = []
            for seed in range(args.seeds):
                model, _ = train(layers, heads, dim, args.steps, seed)
                got.append(accuracy(model, *fresh))
            size = sum(p.value.size for p in model.parameters())
            print(f"{layers} layer, {heads} heads, {dim} wide  {size:>6} params  " + " ".join(f"{a:.1%}" for a in got), flush=True)
        print(f"guessing             {1 / VOCAB:.1%}")
        return

    if args.edit:
        rows = [edit_layer_zero(train(2, 4, 64, args.steps, seed)[0], *fresh) for seed in range(args.seeds)]
        for name in rows[0]:
            print(f"{name:26}" + " ".join(f"{r[name]:6.1%}" for r in rows))
        return

    def log(h):
        if h["step"] % 100 == 0:
            print(f"step {h['step']:5d}  accuracy {h['accuracy']:.1%}  best previous-token head {h['previous']:.2f}  best induction head {h['induction']:.2f}", flush=True)

    model, history = train(2, 4, 64, args.steps, args.seed, log=log)
    whole = accuracy(model, *fresh)
    scores = head_scores(model, *fresh)
    print(f"\naccuracy on fresh sequences: {whole:.1%}\n\nhead   previous  induction  accuracy without it")
    table = []
    for i, att in enumerate(attention_layers(model)):
        for h in range(att.heads):
            att.off = (h,)
            without = accuracy(model, *fresh)
            att.off = ()
            prev, ind = float(scores[i]["previous"][h]), float(scores[i]["induction"][h])
            table.append({"layer": i, "head": h, "previous": prev, "induction": ind, "without": without})
            print(f"{i}.{h}    {prev:8.2f}  {ind:9.2f}  {without:19.1%}")
    if args.save:
        with open(args.save, "w") as f:
            json.dump({"history": history, "accuracy": whole, "heads": table}, f)


if __name__ == "__main__":
    main()
