#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Stage CLI assets into BinRunner over HDC reverse TCP forwarding."""
import hashlib
import os
from pathlib import Path
import socket
import struct
import subprocess
import sys
import time
import zlib

TARGET = os.environ.get("HDC_TARGET")
BR_PORT = os.environ.get("BR_PORT")
TCP_PORT = int(os.environ.get("QWEN4_TCP_PORT", "18956"))
BUNDLE = "com.example.binrunner"
SANDBOX = "data/storage/el2/base/haps/entry/files"
DEST_SUB = "q4-assets"
BLK = 4 * 1024 * 1024
ATTEMPTS = 5


def hdc(*args, timeout=60):
    p = subprocess.run(["hdc", "-t", TARGET, *args], capture_output=True, text=True, timeout=timeout)
    if p.returncode or "[Fail]" in p.stdout + p.stderr:
        raise RuntimeError(f"HDC {args[0]} failed for the selected device")
    return p.stdout.strip()


def shell(command):
    return hdc("shell", "-b", BUNDLE, command, timeout=600)


def ensure_rport():
    port = f"tcp:{TCP_PORT}"
    listing = hdc("fport", "ls")
    if any("[Reverse]" in line and line.split().count(port) == 2 for line in listing.splitlines()):
        return
    if "OK" not in hdc("rport", port, port):
        raise RuntimeError("HDC reverse forwarding failed")


def checksum(path, length):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while length:
            chunk = stream.read(min(BLK, length))
            if not chunk:
                raise ValueError(f"{path.name} changed during staging")
            digest.update(chunk)
            length -= len(chunk)
    return digest.hexdigest()


def matches(remote, expected):
    result = shell(f"sha256sum {remote} 2>/dev/null || true")
    return result.split()[:1] == [expected]


def bootstrap(receiver):
    # This must also work for a weights-only invocation in an empty sandbox.
    digest = checksum(receiver, receiver.stat().st_size)
    dest = f"{SANDBOX}/bin/q4-recv"
    shell(f"mkdir -p {SANDBOX}/bin {SANDBOX}/{DEST_SUB}")
    if not matches(dest, digest):
        hdc("file", "send", "-b", BUNDLE, str(receiver.absolute()), dest)
        if not matches(dest, digest):
            raise RuntimeError("q4-recv failed SHA-256 verification")
    shell(f"chmod 755 {dest}")


def resume_offset(local, partial, total, digest):
    size = int(shell(f"stat -c %s {partial} 2>/dev/null || echo 0"))
    if size == 0:
        return 0
    if 0 < size <= total and matches(partial, digest if size == total else checksum(local, size)):
        return size
    shell(f"rm -f {partial}")
    return 0


def receive(conn, fmt):
    data = bytearray()
    size = struct.calcsize(fmt)
    while len(data) < size:
        chunk = conn.recv(size - len(data))
        if not chunk:
            raise ConnectionError("Receiver disconnected")
        data.extend(chunk)
    return struct.unpack(fmt, data)[0]


def stream_file(conn, path, offset, total):
    conn.settimeout(60)
    if receive(conn, "<Q") != offset:
        raise RuntimeError("Receiver offset changed after prefix verification")
    with path.open("rb") as stream:
        stream.seek(offset)
        in_flight = 0
        while offset < total:
            chunk = stream.read(min(BLK, total - offset))
            if not chunk:
                raise ValueError(f"{path.name} changed during staging")
            conn.sendall(struct.pack("<QII", offset, len(chunk), zlib.crc32(chunk)))
            conn.sendall(chunk)
            in_flight += 1
            offset += len(chunk)
            while in_flight >= 2 or (offset == total and in_flight):
                if receive(conn, "<I") != 0x4F4B3031:
                    raise RuntimeError("Invalid block acknowledgement")
                in_flight -= 1
            if offset % (64 * 1024 * 1024) == 0 or offset == total:
                print(f"{path.name} {offset / 1048576:.1f}/{total / 1048576:.1f} MiB", flush=True)
    conn.sendall(struct.pack("<QII", offset, 0, 0))
    if receive(conn, "<I") != 0x444F4E45:
        raise RuntimeError("Missing completion acknowledgement")


def transfer(path, relative, offset, total):
    ensure_rport()
    with socket.create_server(("127.0.0.1", TCP_PORT), backlog=1) as server:
        server.settimeout(30)
        command = ["br", "-t", TARGET, "-p", BR_PORT, "run", "--timeout", "1800",
                   f"@/bin/q4-recv {TCP_PORT} @/{relative} {total}"]
        with subprocess.Popen(command, stdout=subprocess.PIPE, text=True) as proc:
            try:
                conn, _ = server.accept()
                with conn:
                    stream_file(conn, path, offset, total)
                output, _ = proc.communicate(timeout=30)
                if proc.returncode or f"Q4_RECV_DONE {total}" not in output:
                    raise RuntimeError("BinRunner did not confirm completion")
            finally:
                if proc.poll() is None:
                    proc.kill()


def send_file_tcp(local_path: Path, remote_rel: str):
    total = local_path.stat().st_size
    if not total:
        raise ValueError(f"Empty asset {local_path.name}")
    digest = checksum(local_path, total)
    dest = f"{SANDBOX}/{remote_rel}"
    partial = dest + ".part"
    for attempt in range(1, ATTEMPTS + 1):
        try:
            if not matches(dest, digest):
                offset = resume_offset(local_path, partial, total, digest)
                if offset < total:
                    transfer(local_path, remote_rel + ".part", offset, total)
                    if not matches(partial, digest):
                        raise RuntimeError(f"SHA-256 mismatch for {remote_rel}")
                # Keep the existing model available until replacement is verified.
                if shell(f"mv -f {partial} {dest} && echo OK") != "OK":
                    raise RuntimeError(f"Failed to publish {remote_rel}")
            if remote_rel.startswith("bin/"):
                shell(f"chmod 755 {dest}")
            print(f"Verified {remote_rel}", flush=True)
            return
        except (OSError, RuntimeError, subprocess.TimeoutExpired) as exc:
            if attempt == ATTEMPTS:
                raise
            print(f"Retry {attempt}/{ATTEMPTS} for {remote_rel} ({exc})", flush=True)
            time.sleep(2)


def main():
    if not TARGET or not BR_PORT:
        sys.exit("Set HDC_TARGET and BR_PORT for the selected device before staging")
    exp_dir = Path(os.environ.get("QWEN4_OUT_DIR", "./qwen4_assets"))
    root = Path(__file__).resolve().parents[3]
    k_dir = Path(os.environ.get("QWEN4_GRAPH_DIR", os.environ.get("QWEN4_PREBUILT_DIR", exp_dir)))
    rt_dir = Path(os.environ.get("QWEN4_BIN_DIR", root / "build_q4"))

    which = sys.argv[1:] or ["bin", "small", "experts", "ple"]
    if set(which) - {"bin", "small", "experts", "ple"}:
        sys.exit("Select bin, small, experts or ple")
    bootstrap(rt_dir / "q4-recv")
    if "bin" in which:
        for lp, rrel in [
            (rt_dir / "q4-chat", "bin/q4-chat"),
            (k_dir / "q4-context-32768-v3.msl", f"{DEST_SUB}/q4-context-32768-v3.msl"),
            (k_dir / "q4-prefill-resident-s256.msl", f"{DEST_SUB}/q4-prefill-resident-s256.msl"),
            (k_dir / "q4-mega-s4-240.msl", f"{DEST_SUB}/q4-mega-s4-240.msl"),
            (k_dir / "q4-dflash-whole-240-les.msl", f"{DEST_SUB}/q4-dflash-whole-240-les.msl"),
            (k_dir / "q4-ranked-v1.msl", f"{DEST_SUB}/q4-ranked-v1.msl"),
            (k_dir / "q4-decode-v1.msl", f"{DEST_SUB}/q4-decode-v1.msl"),
        ]:
            if lp.exists():
                send_file_tcp(lp, rrel)
    if "small" in which:
        for fn in [
            "q4-resident-l510.json",
            "q4-ple-proj.bin",
            "q4-dflash2-qat-v2-w4-i8mm.bin",
            "q4-dflash2-qat-w4-i8mm.bin",
            "q4-dflash2-w4-i8mm.bin",
            "q4-predictors-v2-i8.bin",
            "q4-lmhead-xnor1b.bin",
            "q4-dflash2-codebooks.bin",
            "q4-lmhead-w4-i8mm.bin",
            "q4-embed-bf16.bin",
            "q4-resident-l510.bin",
        ]:
            p = exp_dir / fn
            if p.exists():
                send_file_tcp(p, f"{DEST_SUB}/{fn}")
    if "experts" in which:
        send_file_tcp(exp_dir / "q4-experts-s4-l510.bin", f"{DEST_SUB}/q4-experts-s4-l510.bin")
    if "ple" in which:
        send_file_tcp(exp_dir / "q4-ple-i8.bin", f"{DEST_SUB}/q4-ple-i8.bin")


if __name__ == "__main__":
    main()
