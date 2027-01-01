import unittest
import numpy as np
from train_digits import train, normalization


class ComparisonTests(unittest.TestCase):
    def test_constant_feature_is_ignored_for_unseen_values(self):
        mean, scale = normalization(np.array([[1., 3.], [1., 5.]]))
        probe = (np.array([16., 5.]) - mean) * scale
        np.testing.assert_allclose(probe, [0., 1.])

    def test_seeds_control_independent_sources_of_variation(self):
        def run(seed, order):
            return train(epochs=1, seed=seed, split_seed=0, order_seed=order, verbose=False)

        a, b, c, d = run(0, 19), run(1, 19), run(0, 20), run(0, 19)
        for result in (b, c, d):
            for x, y in zip(a[1:], result[1:]):
                np.testing.assert_array_equal(x, y)
        for result in (b, c):
            self.assertFalse(np.array_equal(a[0].forward(a[3]), result[0].forward(a[3])))
        np.testing.assert_array_equal(a[0].forward(a[3]), d[0].forward(d[3]))
