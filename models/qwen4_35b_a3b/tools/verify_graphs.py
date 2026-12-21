#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Verify separately supplied device graphs without copying them into the checkout."""
import argparse
import hashlib
import json
from pathlib import Path

MANIFEST = Path(__file__).resolve().parents[1] / "weights_manifest.json"
PREFILL = ("q4-prefill-resident-s256.msl", "q4-mega-s4-240.msl")
VERIFIERS = {
    "ranked": "q4-ranked-v1.msl",
    "32k": "q4-context-32768-v3.msl",
    "decode": "q4-decode-v1.msl",
    "legacy": "q4-dflash-whole-240-les.msl",
    "count": "q4-count-v1.msl",
}


def graph_metadata():
    rows = json.loads(MANIFEST.read_text(encoding="utf-8"))["compiled_npu_graphs"]
    entries = {item["filename"]: item for item in rows}
    if len(rows) != len(entries) or set(entries) != set(PREFILL).union(VERIFIERS.values()):
        raise ValueError("Unexpected graph manifest")
    return entries


def verify_file(path, entry):
    if path.stat().st_size != entry["bytes"]:
        raise ValueError(f"Size mismatch for {path.name}")
    if hashlib.sha256(path.read_bytes()).hexdigest() != entry["sha256"]:
        raise ValueError(f"SHA-256 mismatch for {path.name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Local directory containing the external .msl files")
    parser.add_argument("--verifier", choices=VERIFIERS, default="ranked")
    args = parser.parse_args()
    entries = graph_metadata()
    # The 32K package includes its own expert graph with a smaller bank.
    prefill = PREFILL[:1] if args.verifier == "32k" else PREFILL
    for name in (*prefill, VERIFIERS[args.verifier]):
        try:
            verify_file(args.directory / name, entries[name])
        except (OSError, ValueError) as error:
            parser.error(f"Cannot verify {name} ({error})")
        print(f"Verified {name}")


if __name__ == "__main__":
    main()
