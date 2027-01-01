"""Compare initial weights on identical examples and batch orders."""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

from train_digits import normalization, train

SPLIT = 0
ORDER = 19
SEEDS = range(5)


def experiment():
    x, y = load_digits(return_X_y=True)
    fit, test = train_test_split(np.arange(len(y)), test_size=0.2,
                                 stratify=y, random_state=SPLIT)
    # Raw grayscale units keep constant background pixels from dominating distance.
    centers = np.stack([x[fit][y[fit] == k].mean(axis=0) for k in range(10)])
    distance = ((x[test, None] - centers) ** 2).sum(axis=2)
    baseline = distance.argmin(axis=1)
    votes = []
    for seed in SEEDS:
        model, _, _, inputs, labels = train(seed=seed, split_seed=SPLIT,
                                           order_seed=ORDER, verbose=False)
        np.testing.assert_array_equal(labels, y[test])
        mean, scale = normalization(x[fit])
        np.testing.assert_allclose(inputs, (x[test] - mean) * scale)
        votes.append(model.predict(inputs))
    return dict(split=SPLIT, order=ORDER, seeds=list(SEEDS), training=len(fit),
                cases=[dict(id=int(idx), pixels=x[idx].astype(int).tolist(),
                            label=int(y[idx]), baseline=int(baseline[i]),
                            votes=[int(v[i]) for v in votes])
                       for i, idx in enumerate(test)])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    result = experiment()
    args.output.write_text(json.dumps(result, separators=(',', ':')) + '\n')
    cases = result['cases']
    hits = np.array([np.array(c['votes']) == c['label'] for c in cases])
    print('correct by seed', hits.sum(0), 'mean', hits.mean())
    print('baseline correct', sum(c['baseline'] == c['label'] for c in cases))
    print('cases by correct votes (0 to 5)', np.bincount(hits.sum(1), minlength=6))
