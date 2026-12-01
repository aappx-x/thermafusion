import unittest

import numpy as np
import torch

from data import corrupt
from model import combine, haar, statistics, weights
from validation import report


class NumericalTests(unittest.TestCase):
    def test_haar_orientation_and_inversion(self):
        image = np.array([[1., 2.], [3., 4.]])
        np.testing.assert_allclose(haar(image), [1, 1, 2, 2, 0, 0])
        np.testing.assert_allclose(haar(image), haar(8-image))
        np.testing.assert_allclose(haar(np.ones((2, 2))), np.zeros(6))

    def test_uncertainty(self):
        draws = torch.tensor([[[10., 0.]], [[0., 10.]]])
        p, cues = statistics(draws, draws[0])
        np.testing.assert_allclose(p, [[0.5, 0.5]])
        self.assertGreater(cues[0, 2], 0.69)
        self.assertAlmostEqual(cues[0, 2], cues[0, 0]-cues[0, 4])
        _, repeated = statistics(draws[:1].repeat(4, 1, 1), draws[0])
        self.assertAlmostEqual(repeated[0, 2], 0)

    def test_direction_and_extremes(self):
        values = np.array([[-100, 0], [0, 0], [10, 0], [1e100, 12]])
        refs = [(np.zeros(2), np.array([0.01, 0.01]))]
        r = weights([values], refs, np.ones((4, 1)), (0, 1))
        self.assertTrue(np.isfinite(r).all())
        self.assertEqual(r[0, 0], r[1, 0])
        self.assertGreater(r[1, 0], r[2, 0])
        self.assertGreater(r[2, 0], r[3, 0])

    def test_fusion_and_fallback(self):
        p = np.broadcast_to([[.8, .2], [.2, .8]], (4, 2, 2))
        r = np.array([[.7, .7], [1, 0], [0, .01], [0, 0]])
        fused, normalized = combine(p, r, (.75, .25))
        np.testing.assert_allclose(normalized.sum(1), [1, 1, 1, 0])
        np.testing.assert_allclose(fused, [[.65, .35], [.8, .2], [.2, .8], [0, 0]])
        missing = report(np.zeros((2, 4)), np.array([0, 1]), np.zeros(2, dtype=bool))
        self.assertNotIn("accuracy", missing)
        self.assertEqual(missing["coverage"], 0)

    def test_noise_is_seeded_and_bounded(self):
        image = np.ones((8, 8), dtype=np.float32) * .5
        a = corrupt(image, "noise", 3, np.random.default_rng(4))
        b = corrupt(image, "noise", 3, np.random.default_rng(4))
        np.testing.assert_array_equal(a, b)
        self.assertTrue(((0 <= a) & (a <= 1)).all())


if __name__ == "__main__":
    unittest.main()
