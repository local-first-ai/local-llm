# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from tools import stage_q4_tcp as stage


class StageTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "asset"
        self.path.write_bytes(b"abcdef")
        self.dest = "q4-assets/asset"
        self.remote = f"{stage.SANDBOX}/{self.dest}"
        self.digest = stage.checksum(self.path, 6)

    def test_receiver_bootstrap(self):
        with patch.object(stage, "hdc", return_value="") as hdc, patch.object(
                stage, "matches", side_effect=[False, True]):
            stage.bootstrap(self.path)
            hdc.assert_any_call("file", "send", "-b", stage.BUNDLE, str(self.path),
                                f"{stage.SANDBOX}/bin/q4-recv")
        with patch.object(stage, "hdc", return_value=""), self.assertRaises(RuntimeError):
            stage.bootstrap(self.path)

    def test_skip_only_matching_digest(self):
        with patch.object(stage, "shell", return_value=self.digest + "  asset"), patch.object(
                stage, "transfer") as transfer:
            stage.send_file_tcp(self.path, self.dest)
            transfer.assert_not_called()

    def test_changed_file_and_corrupt_prefix(self):
        stale = "0" * 64
        with patch.object(stage, "shell", side_effect=[stale, "3", stale, "", self.digest, "OK"]) as shell, \
                patch.object(stage, "transfer") as transfer:
            stage.send_file_tcp(self.path, self.dest)
            shell.assert_any_call(f"rm -f {self.remote}.part")
            transfer.assert_called_once_with(self.path, self.dest + ".part", 0, 6)

    def test_verified_resume(self):
        prefix = stage.checksum(self.path, 3)
        with patch.object(stage, "shell", side_effect=["", "3", prefix, self.digest, "OK"]), \
                patch.object(stage, "transfer") as transfer:
            stage.send_file_tcp(self.path, self.dest)
            transfer.assert_called_once_with(self.path, self.dest + ".part", 3, 6)

    def test_verification_failure_never_publishes_and_retries_are_bounded(self):
        with patch.object(stage, "shell", side_effect=["", "0", "bad"] * stage.ATTEMPTS) as shell, \
                patch.object(stage, "transfer") as transfer, patch.object(stage.time, "sleep"):
            with self.assertRaisesRegex(RuntimeError, "SHA-256"):
                stage.send_file_tcp(self.path, self.dest)
            self.assertEqual(transfer.call_count, stage.ATTEMPTS)
            self.assertFalse(any(c.args[0].startswith("mv ") for c in shell.call_args_list))
