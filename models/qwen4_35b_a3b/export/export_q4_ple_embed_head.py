#!/usr/bin/env python3
"""Export Qwen4-35B-A3B PLE n-gram table (INT8 per-row), PLE projections, embed_tokens (BF16),
and ARMv8.6 I8MM W4-G128 LM head (q4-lmhead-w4-i8mm.bin).
"""
import concurrent.futures
import hashlib
import json
import os
import struct
import time
from pathlib import Path
import numpy as np

if __package__:
    from .q4_s4 import quantize_mse_s4_g128
else:
    from q4_s4 import quantize_mse_s4_g128

MODEL_DIR = Path(os.environ.get("QWEN4_MODEL_DIR", "./Qwen4-35B-A3B"))
OUT_DIR = Path(os.environ.get("QWEN4_OUT_DIR", "./qwen4_assets"))

PLE_SHARDS = 128
PLE_ROWS_PER_SHARD = 1250028
PLE_DIM = 128
PLE_ROW_BYTES = 130  # 128 int8 + 2B fp16 scale (compact, rel_err=0.0065)
PLE_SHARD_BYTES = PLE_ROWS_PER_SHARD * PLE_ROW_BYTES
PLE_TOTAL_BYTES = PLE_SHARDS * PLE_SHARD_BYTES


def load_raw_tensor(weight_map, shard_headers, key):
    fn = weight_map[key]
    base, hdr = shard_headers[fn]
    info = hdr[key]
    off0, off1 = info["data_offsets"]
    with open(MODEL_DIR / fn, "rb") as f:
        f.seek(base + off0)
        raw = f.read(off1 - off0)
    return raw, info["shape"], info["dtype"]


def bf16_to_f32(raw: bytes, shape) -> np.ndarray:
    u16 = np.frombuffer(raw, dtype=np.uint16).reshape(shape)
    return (u16.astype(np.uint32) << 16).view(np.float32)


def export_ple_shard(s: int, weight_map: dict, shard_headers: dict) -> tuple[int, str]:
    key = f"model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{s}.weight"
    raw, shape, _ = load_raw_tensor(weight_map, shard_headers, key)
    assert tuple(shape) == (PLE_ROWS_PER_SHARD, PLE_DIM)
    # Process in 125k-row chunks to keep memory tiny & L3 hot
    out = bytearray(PLE_SHARD_BYTES)
    mv = memoryview(out)
    u16 = np.frombuffer(raw, dtype=np.uint16).reshape(PLE_ROWS_PER_SHARD, PLE_DIM)
    chunk = 62500
    for r0 in range(0, PLE_ROWS_PER_SHARD, chunk):
        r1 = min(r0 + chunk, PLE_ROWS_PER_SHARD)
        w = (u16[r0:r1].astype(np.uint32) << 16).view(np.float32)
        sc_f16 = np.maximum(np.max(np.abs(w), axis=-1, keepdims=True) / 127.0, 1e-7).astype(np.float16)
        sc_f32 = sc_f16.astype(np.float32)
        q = np.clip(np.rint(w / sc_f32), -127.0, 127.0).astype(np.int8)
        # Pack [r1-r0, 130] bytes: 128 int8 + 2B fp16
        blk = np.empty((r1 - r0, PLE_ROW_BYTES), dtype=np.uint8)
        blk[:, :128] = q.view(np.uint8)
        blk[:, 128:130] = sc_f16.view(np.uint8).reshape(r1 - r0, 2)
        mv[r0 * PLE_ROW_BYTES : r1 * PLE_ROW_BYTES] = blk.tobytes()

    fd = os.open(str(OUT_DIR / "q4-ple-i8.bin"), os.O_WRONLY)
    try:
        off = s * PLE_SHARD_BYTES
        written = 0
        while written < PLE_SHARD_BYTES:
            n = os.pwrite(fd, mv[written : written + 16 * 1024 * 1024], off + written)
            written += n
    finally:
        os.close(fd)
    return s, hashlib.sha256(out).hexdigest()


def pack_w4_i8mm_direct(q_nk: np.ndarray, sc_ng_f16: np.ndarray):
    """Exact ARMv8.6 I8MM W4-G128 layout (same as export_dflash_w4.py & DFlashHeadM16):
      packed: [N//8, G, 16, 32] uint8
      scales: [N//8, G, 8] float32 (pre-multiplied for zero-overhead CPU I8MM!)
    """
    N, K = q_nk.shape
    G = K // 128
    q_np = q_nk.reshape(N // 8, 8, G, 16, 8).transpose(0, 2, 3, 1, 4)
    u = (q_np.astype(np.int16) & 0xF).astype(np.uint8)
    r01 = u[:, :, :, 0:2, :].reshape(N // 8, G, 16, 16)
    r23 = u[:, :, :, 2:4, :].reshape(N // 8, G, 16, 16)
    r45 = u[:, :, :, 4:6, :].reshape(N // 8, G, 16, 16)
    r67 = u[:, :, :, 6:8, :].reshape(N // 8, G, 16, 16)
    p0 = r01 | (r23 << 4)
    p1 = r45 | (r67 << 4)
    packed = np.ascontiguousarray(np.concatenate([p0, p1], axis=-1))
    scales = np.ascontiguousarray(sc_ng_f16.astype(np.float32).reshape(N // 8, 8, G).transpose(0, 2, 1))
    return packed, scales


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    idx_data = json.loads((MODEL_DIR / "model.safetensors.index.json").read_text())
    weight_map = idx_data["weight_map"]
    shard_headers = {}
    for fname in sorted(set(weight_map.values())):
        with open(MODEL_DIR / fname, "rb") as f:
            hlen, = struct.unpack("<Q", f.read(8))
            hdr = json.loads(f.read(hlen))
            shard_headers[fname] = (8 + hlen, hdr)

    # 1. Export embed_tokens BF16 (1.02 GB)
    emb_path = OUT_DIR / "q4-embed-bf16.bin"
    raw_emb, emb_shape, emb_dt = load_raw_tensor(weight_map, shard_headers, "model.language_model.embed_tokens.weight")
    assert tuple(emb_shape) == (248320, 2048) and emb_dt == "BF16"
    emb_path.write_bytes(raw_emb)
    print(f"[1/4] Exported {emb_path.name} ({len(raw_emb):,} B) in {time.time()-t0:.1f}s", flush=True)

    # 2. Export PLE projections + metadata (q4-ple-proj.bin, ~42 MB FP16/FP32)
    t1 = time.time()
    p = "model.language_model.layers.1.ple"
    key_proj = bf16_to_f32(*load_raw_tensor(weight_map, shard_headers, f"{p}.key_proj.weight")[:2]).astype(np.float16)
    val_proj = bf16_to_f32(*load_raw_tensor(weight_map, shard_headers, f"{p}.value_proj.weight")[:2]).astype(np.float16)
    norm_key = bf16_to_f32(*load_raw_tensor(weight_map, shard_headers, f"{p}.norm_key.weight")[:2])
    norm_qry = bf16_to_f32(*load_raw_tensor(weight_map, shard_headers, f"{p}.norm_query.weight")[:2])
    norm_cnv = bf16_to_f32(*load_raw_tensor(weight_map, shard_headers, f"{p}.norm_conv.weight")[:2])
    conv1d = bf16_to_f32(*load_raw_tensor(weight_map, shard_headers, f"{p}.conv1d.weight")[:2]).reshape(8192, 4)
    mult = np.frombuffer(load_raw_tensor(weight_map, shard_headers, f"{p}.ple_embedding.layer_multipliers")[0], dtype=np.int64)
    offs = np.frombuffer(load_raw_tensor(weight_map, shard_headers, f"{p}.ple_embedding.ngram_heads_offsets")[0], dtype=np.int64)
    vsiz = np.frombuffer(load_raw_tensor(weight_map, shard_headers, f"{p}.ple_embedding.ngram_heads_vocab_sizes")[0], dtype=np.int64)
    # Also pack W4-I8MM version of key_proj (8192x2048) and val_proj (2048x2048) or keep FP16 (only 42 MB total!)
    # Actually pack S8 per-row for key_proj & val_proj -> only 21 MB + fast ARMv8.6 I8MM!
    def pack_s8(w_f16):
        wf = w_f16.astype(np.float32)
        sc = np.maximum(np.max(np.abs(wf), axis=-1, keepdims=True) / 127.0, 1e-7).astype(np.float32)
        q = np.clip(np.rint(wf / sc), -127.0, 127.0).astype(np.int8)
        return q, sc.squeeze(-1)
    kp_q, kp_sc = pack_s8(key_proj)
    vp_q, vp_sc = pack_s8(val_proj)
    ple_proj_path = OUT_DIR / "q4-ple-proj.bin"
    with ple_proj_path.open("wb") as f:
        # Magic "Q4PL", ver=1, hidden=2048, hc=4, row_bytes=130, eos_id=248044
        f.write(struct.pack("<6I", 0x5134504C, 1, 2048, 4, PLE_ROW_BYTES, 248044))
        f.write(mult.tobytes())       # 3 * 8 = 24 B
        f.write(offs.tobytes())       # 16 * 8 = 128 B
        f.write(vsiz.tobytes())       # 16 * 8 = 128 B
        f.write(norm_key.tobytes())   # 8192 * 4 B
        f.write(norm_qry.tobytes())   # 8192 * 4 B
        f.write(norm_cnv.tobytes())   # 8192 * 4 B
        f.write(conv1d.tobytes())     # 8192 * 4 * 4 B
        f.write(kp_q.tobytes())       # 8192 * 2048 B
        f.write(kp_sc.tobytes())      # 8192 * 4 B
        f.write(vp_q.tobytes())       # 2048 * 2048 B
        f.write(vp_sc.tobytes())      # 2048 * 4 B
    print(f"[2/4] Exported {ple_proj_path.name} ({ple_proj_path.stat().st_size:,} B) in {time.time()-t1:.1f}s", flush=True)

    # 3. Export LM head W4-I8MM (270.7 MB, 4 tiles x 62080 rows, zero bias, magic "Q4LH")
    t2 = time.time()
    raw_lm, lm_shape, _ = load_raw_tensor(weight_map, shard_headers, "lm_head.weight")
    assert tuple(lm_shape) == (248320, 2048)
    lm_f32 = bf16_to_f32(raw_lm, lm_shape)
    tile_rows = 62080
    lm_path = OUT_DIR / "q4-lmhead-w4-i8mm.bin"
    def quant_tile(t_idx):
        sub = lm_f32[t_idx * tile_rows : (t_idx + 1) * tile_rows]
        q, sc_gn = quantize_mse_s4_g128(sub)
        return pack_w4_i8mm_direct(q, sc_gn.T)
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        tiles = list(ex.map(quant_tile, range(4)))
    # Also export final hyper_connection_mixer inside header/tail of lmhead or resident!
    def align64(v): return (v + 63) & ~63
    off = 256
    p_offs, s_offs = [], []
    for t in range(4):
        off = align64(off); p_offs.append(off); off += tiles[t][0].nbytes
        off = align64(off); s_offs.append(off); off += tiles[t][1].nbytes
    total_sz = align64(off)
    hdr = struct.pack("<IIIIIIQ4Q4Q", 0x51344C48, 1, 4, tile_rows, 2048, 128, total_sz, *p_offs, *s_offs)
    hdr = hdr.ljust(256, b"\x00")
    with lm_path.open("wb") as f:
        f.write(hdr)
        for t in range(4):
            f.seek(p_offs[t]); f.write(tiles[t][0].tobytes())
            f.seek(s_offs[t]); f.write(tiles[t][1].tobytes())
        f.truncate(total_sz)
    print(f"[3/4] Exported {lm_path.name} ({lm_path.stat().st_size:,} B) in {time.time()-t2:.1f}s", flush=True)

    # 4. Export PLE 128 shards -> q4-ple-i8.bin (20.80 GB)
    t3 = time.time()
    ple_bin = OUT_DIR / "q4-ple-i8.bin"
    with ple_bin.open("wb") as f:
        f.truncate(PLE_TOTAL_BYTES)
    shard_hashes = {}
    with concurrent.futures.ProcessPoolExecutor(max_workers=16) as ex:
        futs = [ex.submit(export_ple_shard, s, weight_map, shard_headers) for s in range(PLE_SHARDS)]
        done = 0
        for fut in concurrent.futures.as_completed(futs):
            s, h = fut.result()
            shard_hashes[s] = h
            done += 1
            if done % 32 == 0 or done == PLE_SHARDS:
                print(f"  [4/4] PLE shards {done}/{PLE_SHARDS} ({time.time()-t3:.1f}s)", flush=True)
    (OUT_DIR / "q4-ple-i8.json").write_text(json.dumps({
        "shards": PLE_SHARDS, "rows_per_shard": PLE_ROWS_PER_SHARD,
        "row_bytes": PLE_ROW_BYTES, "total_bytes": PLE_TOTAL_BYTES,
        "shard_sha256": {str(k): shard_hashes[k] for k in sorted(shard_hashes)},
    }, indent=2) + "\n")
    print(f"ALL PLE/EMBED/LMHEAD DONE in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
