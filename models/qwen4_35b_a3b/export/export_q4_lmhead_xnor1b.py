#!/usr/bin/env python3
"""Export the 1-bit XNOR candidate index for the LM head."""
import os
import json, struct, time
from pathlib import Path
import numpy as np

MODEL_DIR = Path(os.environ.get("QWEN4_MODEL_DIR", "./Qwen4-35B-A3B"))
OUT_DIR = Path(os.environ.get("QWEN4_OUT_DIR", "./qwen4_assets"))
XNOR_PATH = OUT_DIR / "q4-lmhead-xnor1b.bin"


def load_lm_head_bf16() -> np.ndarray:
    idx = json.loads((MODEL_DIR / "model.safetensors.index.json").read_text())
    fn = idx["weight_map"]["lm_head.weight"]
    with open(MODEL_DIR / fn, "rb") as f:
        hlen, = struct.unpack("<Q", f.read(8))
        hdr = json.loads(f.read(hlen))
        off0, off1 = hdr["lm_head.weight"]["data_offsets"]
        f.seek(8 + hlen + off0)
        raw = f.read(off1 - off0)
    u16 = np.frombuffer(raw, dtype=np.uint16).reshape(248320, 2048)
    return (u16.astype(np.uint32) << 16).view(np.float32)


def main():
    t0 = time.time()
    W = load_lm_head_bf16()  # [248320, 2048] FP32
    V, K = W.shape
    assert (V, K) == (248320, 2048)
    print(f"Loaded lm_head.weight [{V}, {K}] in {time.time()-t0:.2f}s", flush=True)

    # 1-bit sign weights: bit=1 if W >= 0 else 0, packed LSB-first into [V, 256] uint8
    # Plus optimal per-row FP16 scale alpha_v = mean(|W[v]|) (minimizes ||W_v - alpha_v * sign(W_v)||_2^2!)
    t1 = time.time()
    bits = (W >= 0.0).astype(np.uint8)
    packed = np.packbits(bits, axis=1, bitorder="little")  # [V, 256] uint8
    alpha = np.mean(np.abs(W), axis=1).astype(np.float16)  # [V] fp16
    assert packed.shape == (V, 256) and alpha.shape == (V,)

    # Write q4-lmhead-xnor1b.bin:
    # Header (64 B): magic="Q4X1" (0x31583451), ver=1, vocab=248320, hidden=2048, bits_off=64, alpha_off=64+V*256
    bits_off = 64
    alpha_off = bits_off + packed.nbytes
    total_sz = alpha_off + alpha.nbytes
    hdr = struct.pack("<IIIIQQ", 0x31583451, 1, V, K, bits_off, alpha_off).ljust(64, b"\x00")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with XNOR_PATH.open("wb") as f:
        f.write(hdr)
        f.write(packed.tobytes())
        f.write(alpha.tobytes())
    print(f"Exported {XNOR_PATH.name} ({total_sz:,} B = {total_sz/1048576:.2f} MiB) in {time.time()-t1:.2f}s", flush=True)


if __name__ == "__main__":
    main()
