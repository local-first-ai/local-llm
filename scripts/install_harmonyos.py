#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Install a locally signed naibao HAP or stage assets in its development sandbox."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import zipfile

BASE = "data/storage/el2/base/haps/entry/files"
COMMON = (
    "q4-embed-bf16.bin", "q4-resident-l510.bin", "q4-resident-l510.json",
    "q4-ple-proj.bin", "q4-ple-i8.bin", "q4-lmhead-w4-i8mm.bin", "q4-lmhead-xnor1b.bin",
    "q4-experts-s4-l510.bin", "q4-dflash2-codebooks.bin", "q4-prefill-resident-s256.msl",
)
DRAFT = ("q4-dflash2-qat-v2-w4-i8mm.bin", "q4-dflash2-qat-w4-i8mm.bin", "q4-dflash2-w4-i8mm.bin")
LONG = "q4-context-32768-v3.msl"
CPU = ("frontend.bin", "speech.txt", "encoder.ms", "decoder.ms", "characters.txt", "det.ms", "rec.ms")
NPU = ("encoder.omc", "SubGraph_0.weight", "det.omc")


def plan(args):
    files = []
    if args.assets:
        folder = args.assets
        def choose(names):
            return next((name for name in names if (folder / name).is_file()), names[0])
        names = [*COMMON, choose(DRAFT)]
        if (folder / LONG).is_file():
            names.append(LONG)
        else:
            names.extend(["q4-mega-s4-240.msl", "q4-decode-v1.msl" if args.decode_graph else
                          choose(("q4-ranked-v1.msl", "q4-dflash-whole-240-les.msl"))])
        for name in ("q4-predictors-v2-i8.bin", "q4-predictors-i8.bin"):
            if (folder / name).is_file():
                names.append(name)
                break
        files.extend(("q4-assets", folder / name) for name in names)
        files.append(("q4-assets", (args.tokenizer_dir or folder) / "tiktoken.model"))
    if args.recognition:
        folder = args.recognition
        names = CPU + NPU if any((folder / name).exists() for name in NPU) else CPU
        files.extend(("recognition-v1", folder / name) for name in names)
    missing = [p.name for _, p in files if not p.is_file() or not p.stat().st_size]
    if missing:
        raise ValueError("Missing or empty files — " + ", ".join(missing))
    return files


def check_hap(hap, bundle, staging):
    with zipfile.ZipFile(hap) as package:
        manifest = json.loads(package.read("module.json"))
        if manifest["app"]["bundleName"] != bundle or manifest["module"]["name"] != "entry":
            raise ValueError("Package identity does not match the requested app")
        if staging and not manifest["app"].get("debug"):
            raise ValueError("Sandbox file transfer needs a development build")
        for lib in ("libqwen4_napi.so", "librecognition_napi.so", "libc++_shared.so"):
            if "libs/arm64-v8a/" + lib not in package.namelist():
                raise ValueError("Missing SDK library " + lib)


def checksum(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def deploy(args, files):
    def hdc(*cmd):
        result = subprocess.run(["hdc", "-t", args.target, *cmd], capture_output=True, text=True)
        if result.returncode or "[Fail]" in result.stdout + result.stderr:
            raise RuntimeError("HDC failed during " + cmd[0] + ". Check the target, signature and sandbox access.")
        return result.stdout.strip()

    def shell(command):
        return hdc("shell", "-b", args.bundle, command)

    if args.hap:
        response = hdc("install", *(["-r"] if args.replace else []), str(args.hap.resolve()))
        if "install bundle successfully" not in response.lower():
            raise RuntimeError("Installation unconfirmed. Verify the HAP signature and device.")
        print("Installed")
    for folder in sorted({name for name, _ in files}):
        shell(f"mkdir -p {BASE}/{folder}")
    for folder, path in files:
        dest = f"{BASE}/{folder}/{path.name}"
        digest = checksum(path)
        if shell(f"sha256sum {dest} 2>/dev/null || true").startswith(digest):
            print("Already verified", path.name)
            continue
        print("Sending", path.name, flush=True)
        hdc("file", "send", "-b", args.bundle, str(path.absolute()), dest)
        if not shell(f"sha256sum {dest}").startswith(digest):
            raise RuntimeError("Transfer verification failed for " + path.name)
        print("Verified", path.name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", help="Explicit HDC target from hdc list targets")
    parser.add_argument("--bundle", required=True, help="Your development bundle name")
    parser.add_argument("--hap", type=Path, help="Signed entry HAP, signature checked by the device")
    parser.add_argument("--replace", action="store_true", help="Update the installed HAP, restarting the app")
    parser.add_argument("--assets", type=Path, help="Exported Qwen4 assets with authorized graphs")
    parser.add_argument("--tokenizer-dir", type=Path, help="Directory holding tiktoken.model if separate")
    parser.add_argument("--decode-graph", action="store_true", help="Use the single-step graph for 2K")
    parser.add_argument("--recognition", type=Path, help="Converted recognition-v1 assets")
    parser.add_argument("--dry-run", action="store_true", help="Check local inputs without invoking HDC")
    args = parser.parse_args()
    if not re.fullmatch(r"[a-zA-Z][a-zA-Z0-9_.]*", args.bundle):
        parser.error("Invalid bundle name")
    if not args.dry_run and not args.target:
        parser.error("Select an explicit --target")
    if not (args.hap or args.assets or args.recognition):
        parser.error("Provide --hap, --assets or --recognition")
    if (args.replace and not args.hap) or ((args.decode_graph or args.tokenizer_dir) and not args.assets):
        parser.error("An option is missing its associated --hap or --assets")
    try:
        files = plan(args)
        if args.hap:
            check_hap(args.hap, args.bundle, bool(files))
        print(f"{len(files)} model files, {sum(p.stat().st_size for _, p in files) / 2**30:.2f} GiB")
        if not args.dry_run:
            deploy(args, files)
    except (ValueError, KeyError, OSError, RuntimeError, zipfile.BadZipFile) as exc:
        parser.exit(1, f"Could not complete installation. {exc}\n")


if __name__ == "__main__":
    main()
