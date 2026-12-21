# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from train.train_acceptance import features, fit_cost, load, masks


class AcceptanceTest(unittest.TestCase):
    def test_features(self):
        data = np.zeros((1, 1, 5, 7))
        data[..., -1] = -1
        data[0, 0, :2] = [[9, .75, 4, 3, 1.5, -1, 0], [9, .25, 1, 12, 0, 15, 2]]
        x = features(data)
        np.testing.assert_allclose(x[0, 0, 0], [
            .75, .75, .5, 0, -1, .25, 1, .5, 0, 1, 0, .4, 1, 1, 0, 0, 1])
        np.testing.assert_allclose(x[0, 0, 1], [
            .25, 2.5, 0, 2.5, .75, -1, .75, .5, .25, 0, 1, .4, 1, 1, 0, 1, 0])
        data[0, 0, :2, -1] = 1
        np.testing.assert_array_equal(x, features(data))

    def test_first_rejection(self):
        prefix, active = masks(np.array([[0, 1, 0, 0, -1], [0, 0, -1, -1, -1]]))
        np.testing.assert_array_equal(prefix, [[1, 0, 0, 0, 0], [1, 1, 0, 0, 0]])
        np.testing.assert_array_equal(active, [[1, 1, 0, 0, 0], [1, 1, 0, 0, 0]])

    def test_load_traces(self):
        x = np.zeros((2, 1, 5, 17), dtype=np.float32)
        y = np.array([[[0, 1, -1, -1, -1]], [[2, -1, -1, -1, -1]]])
        chosen = np.array([[3], [2]])
        timings = np.array([[[3, 5, 12, 1]], [[2, 3, 9, 1]]])
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'traces.npz'
            for names in (['a', 'b'], ['a', 'a']):
                np.savez(path, x=x, y=y, chosen=chosen, timings=timings, names=names)
                if names[0] == names[1]:
                    with self.assertRaises(ValueError):
                        load(path)
                else:
                    for actual, expected in zip(load(path), (x, y, timings, chosen, names)):
                        np.testing.assert_array_equal(actual, expected)

    def test_fit_cost(self):
        timings = np.array([[width, 2 * width + delta, 3 * width + 0.5 * delta, 1]
                            for width in range(2, 7) for delta in (-1, 0, 1)])
        miss, latency, slope, draft = fit_cost(timings)
        np.testing.assert_array_equal(miss, [4, 6, 8, 10, 12])
        np.testing.assert_array_equal(latency, [6, 9, 12, 15, 18])
        self.assertAlmostEqual(slope, 0.5)
        self.assertEqual(draft, 1)

    def test_incomplete_costs(self):
        with self.assertRaises(ValueError):
            fit_cost(np.zeros((1, 4)))
