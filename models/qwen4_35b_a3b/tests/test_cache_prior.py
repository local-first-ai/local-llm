# SPDX-License-Identifier: Apache-2.0
import unittest

import numpy as np

from train.build_cache_prior import train


class PriorTest(unittest.TestCase):
    def setUp(self):
        counts = np.zeros((2, 40, 256), dtype=np.int32)
        counts[:, :-1, 80:88] = 1024
        counts[:, -1, 24:32] = 1
        self.counts = counts

    def test_hot_experts_and_ties(self):
        ranks = train(self.counts)
        self.assertEqual(ranks.dtype, np.uint8)
        for layer in ranks:
            np.testing.assert_array_equal(np.sort(layer), np.arange(256))
        np.testing.assert_array_equal(ranks[0, 80:88], np.arange(8))
        np.testing.assert_array_equal(ranks[-1, 24:32], np.arange(8))
        self.assertEqual(ranks[0, 0], 8)

    def test_reject_incomplete_or_impossible_counts(self):
        for bad in (self.counts[:0], self.counts[:, :-1], self.counts * 2):
            with self.assertRaises(ValueError):
                train(bad)
        self.counts[0, -1, 24] = 0
        with self.assertRaises(ValueError):
            train(self.counts)


if __name__ == "__main__":
    unittest.main()
