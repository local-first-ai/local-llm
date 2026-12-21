# SPDX-License-Identifier: Apache-2.0
"""Portable checks for the client boundary, release policy and HDC helper."""
import json
from pathlib import Path, PurePosixPath
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace
import zipfile

import check_public_files as policy
import install_harmonyos as device


class PublicSource(unittest.TestCase):
    def test_local_files(self):
        for name in ("models/example/benchmarks/results.csv", "train/acceptance/train.npz",
                     "certificates/test.p12", "build/model.omc", "recording.wav", "test.pdf",
                     "apps/harmonyos_chat/AppScope/app.json5", "apps/harmonyos_chat/build-profile.json5",
                     "custom_ops/op.cc", "node_modules/demo/index.js", "recognition-v1/speech.txt"):
            with self.subTest(name=name):
                self.assertIsNotNone(policy.check_path(PurePosixPath(name)))

    def test_private_data(self):
        for data in (b'{"storePass' + b'word":"example"}', b'\x7fELF', b'abc\0xyz',
                     b'-----BEGIN ' + b'PRIVATE KEY-----', b'#include "kernel_' + b'operator.h"'):
            self.assertIsNotNone(policy.check_data(PurePosixPath("source.cc"), data))
        self.assertIsNotNone(policy.check_data(PurePosixPath("photo.png"), b"new picture"))

    def test_only_reviewed_laugh_is_allowed(self):
        clip = PurePosixPath("apps/harmonyos_chat/entry/src/main/resources/rawfile/naiwa_laugh.mp3")
        self.assertIsNone(policy.check_path(clip))
        self.assertIsNone(policy.check_data(clip, (policy.ROOT / clip).read_bytes()))
        self.assertIsNotNone(policy.check_data(clip, b"replacement recording"))
        self.assertIsNotNone(policy.check_path(clip.with_name("recording.mp3")))

    def test_only_reviewed_animation_is_allowed(self):
        clip = PurePosixPath("apps/harmonyos_chat/entry/src/main/resources/rawfile/naiwa_laugh.gif")
        data = (policy.ROOT / clip).read_bytes()
        self.assertIsNone(policy.check_path(clip))
        self.assertIsNone(policy.check_data(clip, data))
        self.assertNotIn(b"NETSCAPE2.0", data)
        self.assertIsNotNone(policy.check_data(clip, data[:-1]))
        self.assertIsNotNone(policy.check_path(clip.with_name("recording.gif")))

    def test_app_depends_only_on_sdk(self):
        app = policy.ROOT / "apps/harmonyos_chat/entry"
        profile = json.loads((app / "build-profile.json5").read_text())
        self.assertNotIn("externalNativeOptions", profile["buildOption"])
        deps = json.loads((app / "oh-package.json5").read_text())["dependencies"]
        for dep in deps.values():
            self.assertTrue(dep.startswith("file:./types/"))
            self.assertNotIn("..", dep)
        for path in (app / "src/main/ets").rglob("*.ets"):
            if "sdk" not in path.parts:
                self.assertNotIn("withNpuMemory", path.read_text())
                self.assertNotIn("librecognition_napi.so", path.read_text())


class Installation(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.args = SimpleNamespace(assets=None, tokenizer_dir=None, recognition=None, decode_graph=False,
                                    bundle="org.example.demo", target="test-target", hap=None, replace=False)

    def create(self, names):
        for name in names:
            (self.folder / name).write_bytes(b"fixture")

    def test_graph_selection(self):
        self.args.assets = self.folder
        self.create([*device.COMMON, device.DRAFT[-1], "tiktoken.model", "q4-ranked-v1.msl",
                     "q4-mega-s4-240.msl", "unrelated.txt"])
        names = [p.name for _, p in device.plan(self.args)]
        self.assertIn("q4-ranked-v1.msl", names)
        self.assertNotIn("unrelated.txt", names)
        self.create([device.LONG, device.DRAFT[0]])
        names = [p.name for _, p in device.plan(self.args)]
        self.assertIn(device.LONG, names)
        self.assertNotIn("q4-ranked-v1.msl", names)
        self.assertNotIn(device.DRAFT[-1], names)

    def test_missing_assets(self):
        self.args.recognition = self.folder
        self.create(device.CPU)
        self.assertEqual(len(device.plan(self.args)), len(device.CPU))
        self.create(["encoder.omc"])
        with self.assertRaises(ValueError):
            device.plan(self.args)

    def test_bundle_and_build_mode(self):
        hap = self.folder / "example.hap"
        with zipfile.ZipFile(hap, "w") as archive:
            archive.writestr("module.json", json.dumps({
                "app": {"bundleName": self.args.bundle, "debug": False}, "module": {"name": "entry"}}))
            for name in ("libqwen4_napi.so", "librecognition_napi.so", "libc++_shared.so"):
                archive.writestr("libs/arm64-v8a/" + name, b"fixture")
        device.check_hap(hap, self.args.bundle, False)
        with self.assertRaises(ValueError):
            device.check_hap(hap, self.args.bundle, True)
        with self.assertRaises(ValueError):
            device.check_hap(hap, "org.example.other", False)

    @patch("install_harmonyos.subprocess.run")
    def test_verify_transfers(self, run):
        self.create(["det.ms"])
        file = self.folder / "det.ms"
        files = [("recognition-v1", file)]
        def reply(output):
            return SimpleNamespace(returncode=0, stdout=output, stderr="")
        run.side_effect = [reply(""), reply(device.checksum(file))]
        device.deploy(self.args, files)
        self.assertEqual(run.call_count, 2)
        run.side_effect = [reply(""), reply(""), reply(""), reply("bad hash")]
        with self.assertRaises(RuntimeError):
            device.deploy(self.args, files)
        self.assertIn("send", run.call_args_list[-2].args[0])
        for call in run.call_args_list:
            self.assertEqual(call.args[0][:3], ["hdc", "-t", self.args.target])
            self.assertIn(self.args.bundle, call.args[0])


if __name__ == "__main__":
    unittest.main()
