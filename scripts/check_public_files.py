#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Check Git index contents, including staged changes. Never print file contents."""
import hashlib
import re
import subprocess
import sys
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
PRIVATE_DIRS = {"benchmarks", "certificates", "signing", "credentials", "secrets", ".ssh",
                ".hvigor", ".idea", ".vscode", ".deveco", ".cxx", "node_modules", "oh_modules", ".venv", "q4-assets", "qwen4_assets", "recognition-v1",
                "custom_ops", "op_kernel", "ascendc_ops", "prebuilt", "kernel_meta"}
BLOCKED = set("""
.p12 .p7b .p7c .pfx .der .jks .cer .crt .csr .pem .key .keystore .mobileprovision
.provision .secret .log .ids .trace .hap .hsp .har .app .so .a .o .bin .npy .npz .onnx
.safetensors .gguf .model .ckpt .pt .pth .f32 .omc .run .whl .zip .gz .bundle
.wav .pcm .mp3 .gif .ogg .m4a .pdf .docx .xlsx .mp4 .mov .db .sqlite .apk .raw .rgb
.ms .weight .msl .om .oat .elf .cce .oic .aicore .kbin .aicpu .tar .xz .7z .tgz .dll .dylib
""".split())
# Reviewed app and demo media and synthetic image test data.
FIXTURES = {
    "docs/media/chat.png": "772e9020cb712031f36724cdc917b36387b19939b17e702ba03e64dd45a725db",
    "docs/media/chat.mp4": "e087d48efce7502d2a79ffd30a9d9a32e946554639e3484ed67db3c1f37ea8d4",
    "apps/harmonyos_chat/entry/src/main/resources/rawfile/naiwa_laugh.gif":
        "c9f3705f616d260cccdf13d0479cb6b250d69e4863f6d8491b35846d263381d8",
    "apps/harmonyos_chat/entry/src/main/resources/rawfile/naiwa_laugh.mp3":
        "2a2b85b3ba48b4ca4df07d865a70dcc47033435f8de5414bdbc1a5cfcdefe3c8",
    "apps/harmonyos_chat/artwork/frog.webp":
        "fdb985ee34253b0f59f852f1e49e1b32e6aa88fdb62da5016810a946badde29e",
    "apps/harmonyos_chat/AppScope/resources/base/media/naibao_front.png":
        "b5ea99e1a60ec78c0ceaea1256150c60ec8e3f8af305f76235ee8ae120ab69bb",
    "apps/harmonyos_chat/entry/src/main/resources/base/media/naibao_front.png":
        "b5ea99e1a60ec78c0ceaea1256150c60ec8e3f8af305f76235ee8ae120ab69bb",
    "tests/data/image_preprocess/input_96x64.jpg":
        "f199ab8af7abc28282a5e6cd2516e10557f10549983a7ed0598d1b133c53faf2",
    "tests/data/image_preprocess/input_96x64.png":
        "2e8a2a19b82e25a5e13a27dbf681c9583cabd973aeaffd310d576099e1e0b883",
    "tests/data/image_preprocess/input_96x64.rgb":
        "6e89e61dfe3ae071800f384b60e8bc88800feb4237f8cf112f1a8dc179ad42b4",
    "tests/data/image_preprocess/golden_64x32.bin":
        "43da03a93185bd53f66583a994af3a493e23fe352d4bfb82cbc79dff60961a15",
    "tests/data/image_preprocess/golden_64x64.bin":
        "20e67352b2f0bce69a5faba9d8e33560dbe999ccdeb09b217732f3c07c97cf68",
}
RULES = {
    "private operator source": (
        rb"(?i)mslite[_-]internal|__aicore[_]_|\bascendc\s*::|"
        rb'#\s*include\s*[<"][^>"\n]*(?:kernel_operator|cce_intrin)\.h'
    ),
    "private key": rb"-----BEGIN (?:[A-Z0-9 ]+ )?PRIVATE KEY-----",
    "credential": rb"(?:gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{35,}|AKIA[A-Z0-9]{16}|sk-[A-Za-z0-9_-]{32,})",
    "embedded login": rb"https?://[^/\s:]+:[^/\s@]+@",
    "signing profile": rb"""(?i)["']?(?:storePassword|keyPassword|keyAlias|storeFile|signingConfig)["']?\s*:""",
    "signing material": rb"""(?i)["']?signingConfigs["']?\s*:\s*\[\s*\{""",
    "secret assignment": rb"""(?i)\b(?:password|api[_-]?key|access[_-]?token|client[_-]?secret)["']?\s*[:=]\s*["'][^"'\n]{4,}["']""",
    "local path": rb"/(?:home|Users|repos|agents|root|mnt)/[A-Za-z0-9_.-]+/",
}


def check_path(path):
    name = path.name.lower()
    if any(p.lower() in PRIVATE_DIRS for p in path.parts) or (path.suffix.lower() in BLOCKED and str(path) not in FIXTURES):
        return "private file or build output"
    if (name.startswith((".env", "id_rsa", "id_ed25519")) or
            name in {"speech.txt", "characters.txt", "tokens.txt", "local.properties", ".netrc", ".npmrc", ".pypirc", "credentials.json"} or
            name.endswith(("credentials.json", "password.txt")) or
            str(path).lower() in {"apps/harmonyos_chat/build-profile.json5",
                                  "apps/harmonyos_chat/appscope/app.json5"} or
            str(path).startswith(("apps/harmonyos_chat/entry/libs/", "apps/harmonyos_chat/entry/types/",
                                  "apps/harmonyos_chat/entry/src/main/ets/sdk/"))):
        return "local settings"
    if any(re.fullmatch(r"mslite[_-]internal", part, re.I) for part in path.parts):
        return "private operator tree"
    return None


def check_data(path, data):
    if (str(path) in FIXTURES or path.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp", ".rgb"}) and (
            hashlib.sha256(data).hexdigest() != FIXTURES.get(str(path))):
        return "unreviewed dataset"
    if data.startswith((b".MSL", b"\x7fELF", b"IMOD", b"version https://git-lfs.github.com/spec/")):
        return "compiled binary or external payload"
    if b"\0" in data and str(path) not in FIXTURES:
        return "unreviewed binary"
    for label, pattern in RULES.items():
        if re.search(pattern, data):
            return label
    return None


def main():
    index = subprocess.check_output(["git", "ls-files", "-s", "-z"], cwd=ROOT)
    rejected = 0
    entries = index.rstrip(b"\0").split(b"\0") if index else []
    for entry in entries:
        meta, name = entry.split(b"\t", 1)
        mode, digest, stage = meta.split()
        path = PurePosixPath(name.decode("utf-8", "surrogateescape"))
        issue = check_path(path)
        if mode not in (b"100644", b"100755") or stage != b"0":
            issue = "unexpected file type or unresolved merge"
        if not issue:
            data = subprocess.check_output(["git", "cat-file", "blob", digest], cwd=ROOT)
            issue = check_data(path, data)
        if issue:
            print(f"{str(path)!r} failed check ({issue})", file=sys.stderr)
            rejected += 1
    print(f"Checked {len(entries)} indexed files, {rejected} rejected")
    return int(bool(rejected) or not entries)


if __name__ == "__main__":
    sys.exit(main())
