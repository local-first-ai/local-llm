# SPDX-License-Identifier: Apache-2.0
import unittest

import numpy as np

from train.train_cross_token import features, fit, header


class TemporalTest(unittest.TestCase):
    def test_scoring_window(self):
        rows = np.broadcast_to(np.arange(8, dtype=np.uint8), (2, 20, 8)).copy()
        rows[1] += 8
        keys = list(features(rows))
        self.assertEqual(len(keys), 19)
        for t, (key, target) in enumerate(keys):
            np.testing.assert_array_equal(rows[:, t + 1], target)
            expected = min(12, max(t - 3, 0)) * 24 + min(7, 2 ** t - 1) * 3
            self.assertEqual(key[0, 0], expected + 2)
            self.assertEqual(key[0, 2], expected + 1)
            self.assertEqual(key[1, 0], 0)
            self.assertEqual(key[1, 8], expected + 2)

    def test_fit_repeated(self):
        data = np.broadcast_to(np.arange(8, dtype=np.uint8), (2, 39, 20, 8))
        table = fit(data)
        self.assertEqual(table.shape, (5, 312))
        self.assertTrue(np.all(table[:, 311] > 240))
        self.assertTrue(np.all(table[:, 0] == 0))
        self.assertIn("kReuseProbability", header(table))
