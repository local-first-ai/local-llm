#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Package a checked Git index as a source archive and single-commit clone."""
import argparse
import gzip
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New directory for the release artifacts")
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists():
        parser.error("Choose a new directory to avoid replacing an existing release")

    def git(*args):
        return subprocess.check_output(["git", *args], cwd=ROOT)

    tree = git("write-tree").strip().decode()
    subprocess.run([sys.executable, "-B", "scripts/check_public_files.py"], cwd=ROOT, check=True)
    git("diff", "--cached", "--check")
    output.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        snapshot = Path(tmp) / "snapshot"
        snapshot.mkdir()
        # Copy only regular files in the scanned index, without checkout
        # filters, ignored files, original commits, remotes or author metadata.
        for item in git("ls-files", "-s", "-z").split(b"\0"):
            if not item:
                continue
            meta, name = item.split(b"\t", 1)
            mode, digest, stage = meta.split()
            if mode not in (b"100644", b"100755") or stage != b"0":
                raise ValueError("Invalid index entry")
            path = snapshot / os.fsdecode(name)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(git("cat-file", "blob", digest))
            path.chmod(int(mode, 8) & 0o777)
        env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
        env.update(GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=os.devnull)
        for role in ("AUTHOR", "COMMITTER"):
            env[f"GIT_{role}_NAME"] = "local-llm source snapshot"
            env[f"GIT_{role}_EMAIL"] = "snapshot@localhost"

        def clean(*args):
            return subprocess.check_output(["git", *args], cwd=snapshot, env=env)

        clean("init", "-q", "-b", "main")
        clean("add", "-f", ".")
        if clean("write-tree").strip().decode() != tree:
            raise ValueError("Index changed or snapshot differs from the checked tree")
        clean("commit", "-qm", "local-llm public source snapshot")
        release = Path(tmp) / "release"
        release.mkdir()
        bundle = release / "local-llm.bundle"
        clean("bundle", "create", str(bundle), "main", "HEAD")
        clean("bundle", "verify", str(bundle))
        archive = release / "local-llm-source.tar.gz"
        archive.write_bytes(gzip.compress(clean("archive", "--prefix=local-llm/", "HEAD"), mtime=0))
        sums = "".join(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.name}\n"
                       for path in (archive, bundle))
        (release / "SHA256SUMS").write_text(sums, encoding="utf-8")
        release.rename(output)
        print(f"Packaged tree {tree} in {output}")


if __name__ == "__main__":
    main()
