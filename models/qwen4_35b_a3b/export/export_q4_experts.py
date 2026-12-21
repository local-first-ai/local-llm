#!/usr/bin/env python3
"""Export all 40x256=10,240 Qwen4-35B-A3B routed experts into 4KB-aligned L510 S16S4 binary.

Format: EXACT match to Mega_S4_v1 & dflash_stream_moe_s4 (1,622,016 B/expert = 396 * 4096 B):
  [0,         1,048,576): gate_up S4 NZ weights:  8 panels of [N=128, K=2048]
  [1,048,576, 1,572,864): down    S4 NZ weights: 16 panels of [N=128, K=512]
  [1,572,864, 1,605,632): gate_up FP16 scales:    [8, 16, 128]
  [1,605,632, 1,622,016): down    FP16 scales:   [16,  4, 128]

Quantization: MSE-optimal symmetric S4 G128 (int4 in [-8, 7], FP16 scale, zero bias).
"""
import argparse
import concurrent.futures
import hashlib
import json
import os
import struct
import time
from pathlib import Path
import numpy as np

if __package__:
    from .q4_s4 import pack_fp16_scales, pack_s4_nz, quantize_mse_s4_g128
else:
    from q4_s4 import pack_fp16_scales, pack_s4_nz, quantize_mse_s4_g128

MODEL_DIR = Path(os.environ.get("QWEN4_MODEL_DIR", "./Qwen4-35B-A3B"))
OUT_DIR = Path(os.environ.get("QWEN4_OUT_DIR", "./qwen4_assets"))
OUT_BIN = OUT_DIR / "q4-experts-s4-l510.bin"
META_JSON = OUT_DIR / "q4-experts-s4-l510.json"

NUM_LAYERS = 40
NUM_EXPERTS = 256
EXP_BYTES = 1622016
LAYER_BYTES = NUM_EXPERTS * EXP_BYTES
TOTAL_BYTES = NUM_LAYERS * LAYER_BYTES


def available_memory():
    """Estimate free bytes on Linux, respecting container limits when available."""
    limits = []
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                limits.append(int(line.split()[1]) * 1024)
    except (OSError, ValueError):
        pass
    root = Path("/sys/fs/cgroup")
    for folder, limit, usage in (
        (root, "memory.max", "memory.current"),
        (root / "memory", "memory.limit_in_bytes", "memory.usage_in_bytes"),
    ):
        try:
            limits.append(max(0, int((folder / limit).read_text()) - int((folder / usage).read_text())))
        except (OSError, ValueError):  # Includes the unlimited v2 value "max".
            continue
    return min(limits, default=0)


def default_workers():
    # Allow 1 GiB per subprocess for the 396 MiB output, one expert's
    # quantization scratch and Python. Leave a quarter free for other work.
    budget = available_memory() * 3 // 4
    return max(1, min(20, os.cpu_count() or 1, budget // (1 << 30)))


def iter_experts(fname: str, base: int, info: dict):
    """Expand only one expert at a time instead of a whole layer of BF16."""
    off0, off1 = info["data_offsets"]
    count, n, k = info["shape"]
    stride = n * k * 2
    if count != NUM_EXPERTS or off1 - off0 != count * stride:
        raise ValueError(f"Invalid expert tensor in {fname}")
    with open(MODEL_DIR / fname, "rb") as f:
        f.seek(base + off0)
        for _ in range(count):
            raw = f.read(stride)
            if len(raw) != stride:
                raise ValueError(f"Incomplete expert tensor in {fname}")
            u16 = np.frombuffer(raw, dtype=np.uint16).reshape(n, k)
            yield (u16.astype(np.uint32) << 16).view(np.float32)


def export_layer(layer: int, weight_map: dict, shard_headers: dict) -> tuple[int, str, float]:
    t0 = time.time()
    gu_key = f"model.language_model.layers.{layer}.mlp.experts.gate_up_proj"
    dn_key = f"model.language_model.layers.{layer}.mlp.experts.down_proj"
    gu_fn = weight_map[gu_key]
    dn_fn = weight_map[dn_key]
    gu = iter_experts(gu_fn, shard_headers[gu_fn][0], shard_headers[gu_fn][1][gu_key])
    dn = iter_experts(dn_fn, shard_headers[dn_fn][0], shard_headers[dn_fn][1][dn_key])

    buf = bytearray(LAYER_BYTES)
    mv = memoryview(buf)
    for e, (gate_up, down) in enumerate(zip(gu, dn)):
        gu_q, gu_sc = quantize_mse_s4_g128(gate_up)
        dn_q, dn_sc = quantize_mse_s4_g128(down)
        base = e * EXP_BYTES
        mv[base + 0 : base + 1048576] = pack_s4_nz(gu_q).tobytes()
        mv[base + 1048576 : base + 1572864] = pack_s4_nz(dn_q).tobytes()
        mv[base + 1572864 : base + 1605632] = pack_fp16_scales(gu_sc).tobytes()
        mv[base + 1605632 : base + 1622016] = pack_fp16_scales(dn_sc).tobytes()

    fd = os.open(str(OUT_BIN), os.O_WRONLY)
    try:
        off = layer * LAYER_BYTES
        written = 0
        while written < LAYER_BYTES:
            n = os.pwrite(fd, mv[written : written + 16 * 1024 * 1024], off + written)
            written += n
    finally:
        os.close(fd)

    digest = hashlib.sha256(buf).hexdigest()
    return layer, digest, time.time() - t0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=default_workers(),
                        help="Parallel layers (default based on available RAM and CPUs)")
    workers = parser.parse_args().workers
    if not 1 <= workers <= NUM_LAYERS:
        parser.error(f"--workers must be between 1 and {NUM_LAYERS}")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    idx_data = json.loads((MODEL_DIR / "model.safetensors.index.json").read_text())
    weight_map = idx_data["weight_map"]

    shard_headers = {}
    for fname in sorted(set(weight_map.values())):
        with open(MODEL_DIR / fname, "rb") as f:
            hlen, = struct.unpack("<Q", f.read(8))
            hdr = json.loads(f.read(hlen))
            shard_headers[fname] = (8 + hlen, hdr)

    with open(OUT_BIN, "wb") as f:
        f.truncate(TOTAL_BYTES)

    print(f"Exporting {NUM_LAYERS} layers ({NUM_LAYERS*NUM_EXPERTS} experts, {TOTAL_BYTES/1e9:.2f} GB) with {workers} workers...", flush=True)
    layer_hashes = {}
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(export_layer, l, weight_map, shard_headers) for l in range(NUM_LAYERS)]
        for fut in concurrent.futures.as_completed(futs):
            layer, digest, dt = fut.result()
            layer_hashes[layer] = digest
            print(f"  layer {layer:2d} done in {dt:.1f}s sha256={digest[:16]}", flush=True)

    meta = {
        "format": "qwen4_l510_s16s4_mse_v1",
        "source_model": str(MODEL_DIR),
        "num_layers": NUM_LAYERS,
        "num_experts": NUM_EXPERTS,
        "expert_bytes": EXP_BYTES,
        "layer_bytes": LAYER_BYTES,
        "total_bytes": TOTAL_BYTES,
        "quant": "mse_symmetric_s4_g128",
        "alphas": [1.0, 0.92, 0.85, 0.78, 0.72, 0.66],
        "layout": {
            "gate_up_w_off": 0, "gate_up_w_bytes": 1048576,
            "down_w_off": 1048576, "down_w_bytes": 524288,
            "gate_up_sc_off": 1572864, "gate_up_sc_bytes": 32768,
            "down_sc_off": 1605632, "down_sc_bytes": 16384,
        },
        "layer_sha256": {str(k): layer_hashes[k] for k in sorted(layer_hashes)},
    }
    META_JSON.write_text(json.dumps(meta, indent=2) + "\n")
    print(f"DONE in {time.time() - t_start:.1f}s -> {OUT_BIN} ({OUT_BIN.stat().st_size} B)", flush=True)


if __name__ == "__main__":
    main()
