# SPDX-License-Identifier: Apache-2.0
import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from export import export_q4_experts as experts
from export import export_q4_ple_embed_head as head
from export import export_q4_resident as resident
from export import q4_s4


def digest(*arrays):
    return hashlib.sha256(b"".join(arr.tobytes() for arr in arrays)).hexdigest()


class ExportTests(unittest.TestCase):
    def test_s4_layouts(self):
        # Golden outputs from the original NZ and I8MM exporters. Two groups
        # per row make transposing scales observable.
        weights = np.arange(128 * 256, dtype=np.float32).reshape(128, 256) % 17 - 8
        weights[::2, :128] *= 2
        q, scales = q4_s4.quantize_mse_s4_g128(weights)
        self.assertEqual(scales.shape, (2, 128))
        self.assertEqual(digest(*resident.pack_s4_mat(weights)),
                         "57d9900272b5cd13b3f3d627c34171e69303695734319a826688693008899f15")
        self.assertEqual(digest(*head.pack_w4_i8mm_direct(q, scales.T)),
                         "bfff582489f9d75ffe15a5bd69ace838423b37a20909c46e5cd84291e8dc73ad")

    def test_bf16_expert_stream(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(experts, "NUM_EXPERTS", 2):
            path = Path(tmp) / "experts"
            data = np.arange(12, dtype=np.float32).reshape(2, 2, 3)
            path.write_bytes(b"header" + (data.view(np.uint32) >> 16).astype(np.uint16).tobytes())
            info = {"shape": data.shape, "data_offsets": [2, 26]}
            np.testing.assert_array_equal(list(experts.iter_experts(path, 4, info)), data)
            path.write_bytes(path.read_bytes()[:-1])
            with self.assertRaises(ValueError):
                list(experts.iter_experts(path, 4, info))

    def test_worker_budget(self):
        with patch.object(experts.os, "cpu_count", return_value=16):
            for gib, expected in [(0, 1), (1, 1), (8, 6), (64, 16)]:
                with patch.object(experts, "available_memory", return_value=gib << 30):
                    self.assertEqual(experts.default_workers(), expected)
