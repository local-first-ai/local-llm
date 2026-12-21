# SPDX-License-Identifier: Apache-2.0
import hashlib
import os
from pathlib import Path
import struct
import tempfile
import unittest

from tools.verify_graphs import VERIFIERS, graph_metadata, verify_file


class GraphTest(unittest.TestCase):
    def test_graph_manifest(self):
        for entry in graph_metadata().values():
            self.assertFalse(entry["tracked_in_git"])
            self.assertGreater(entry["bytes"], 0)
            self.assertRegex(entry["sha256"], r"^[0-9a-f]{64}$")

    def test_verifier(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "fixture"
            path.write_bytes(b"test")
            entry = {"bytes": 4, "sha256": hashlib.sha256(b"test").hexdigest()}
            verify_file(path, entry)
            for incorrect in (b"fail", b"truncated"):
                path.write_bytes(incorrect)
                with self.assertRaises(ValueError):
                    verify_file(path, entry)

    @unittest.skipUnless(os.environ.get("QWEN4_GRAPH_DIR"), "External graph directory not configured")
    def test_artifact(self):
        name = VERIFIERS["decode"]
        path = Path(os.environ["QWEN4_GRAPH_DIR"]) / name
        if not path.is_file():
            self.skipTest("Optional single graph unavailable")
        verify_file(path, graph_metadata()[name])
        data = path.read_bytes()
        magic, version, fields, graphs = struct.unpack_from('<4sIII', data)
        self.assertEqual((magic, version, graphs), (b'.MSL', 1, 1))
        pos = 24
        for _ in range(fields):
            pos += 4 + struct.unpack_from('<I', data, pos)[0]
            pos += 8 + struct.unpack_from('<I', data, pos + 4)[0]
        key, start, size = struct.unpack_from('<64sQQ', data, pos)
        self.assertEqual(key.rstrip(b'\0'), b'q4_decode_step.omc')
        self.assertGreater(size, 0)
        self.assertLessEqual(start + size, len(data))
        model = data[start:start + size]
        for name in ('step_command', 'draft_exchange', 'acceptance_exchange',
                     'ple_exchange', 'score_exchange', 'target_ids'):
            self.assertIn(name.encode(), model, name)
        for layer in range(40):
            self.assertIn(f'l{layer}_control'.encode(), model, str(layer))
