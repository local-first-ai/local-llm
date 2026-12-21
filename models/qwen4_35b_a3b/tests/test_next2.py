# SPDX-License-Identifier: Apache-2.0
import tempfile
import unittest
from pathlib import Path

import numpy as np

from train.train_next2 import fit, hits, indicators, read_traces, train


class Next2Test(unittest.TestCase):
    def test_traces(self):
        data = np.broadcast_to(np.arange(8, dtype=np.uint8), (2, 39, 1024, 8)).copy()
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "routes.bin"
            data.tofile(path)
            encoded = indicators(read_traces([path]), 38)
            self.assertEqual(encoded.shape, (2048, 256))
            self.assertEqual(hits(encoded, encoded), 8)
            data[:1].tofile(path)
            with self.assertRaises(ValueError):
                read_traces([path])
            data[1, 38, 0, 0] = 7
            data.tofile(path)
            with self.assertRaises(ValueError):
                read_traces([path])

    def test_preview_uses_early_source_and_exact_next_layer(self):
        # Vary the per-token signal, leaving exact layer zero uninformative.
        data = np.broadcast_to(np.arange(8, dtype=np.uint8), (2, 77, 1024, 8)).copy()
        for layer in range(38):
            ids = data[:, 39 + layer]
            ids[:, 1::2] += 8
            data[:, layer + 1] = ids + 16
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "preview.bin"
            data.tofile(path)
            trace = read_traces([path], preview=True)
            with self.assertRaises(ValueError):
                read_traces([path])
        raw, (model, baseline) = train(trace, preview=True)
        self.assertEqual(raw[:4], b"QN1E")
        self.assertEqual(len(raw), 4 + 38 * 66048)
        self.assertEqual(model, 8)
        self.assertEqual(baseline, 4)
        w = np.frombuffer(raw, np.int8, 256 * 256, 4 + 512).reshape(256, 256)
        self.assertGreater(w[0, 16], 0)
        self.assertLess(w[0, 24], 0)

    def test_learn_permutation(self):
        x = np.eye(256, dtype=np.float32)
        y = x[:, ::-1]
        w = fit(x, y)
        np.testing.assert_array_equal((w[0] + x @ w[1:]).argmax(1), y.argmax(1))
