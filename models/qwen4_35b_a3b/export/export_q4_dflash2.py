#!/usr/bin/env python3
"""Export RadixArk/Qwen4-35B-A3B-Dflash2 to compact ARMv8.6 I8MM W4-G128 binary:
  - q4-dflash2-w4-i8mm.bin (~140 MB):
      5 causal GQA layers (hidden=2048, inter=6144, q_heads=16, kv_heads=2, head_dim=128)
      + fc.weight (2048, 10240) + grouped convs (attention_conv & mlp_conv, kernel=2, group=16)
      + all RMSNorm weights + candidate_selector.hidden_projection (256, 2048)
  - q4-dflash2-codebooks.bin (~130 MB mmap, 0 MB heap):
      predecessor_codebook (248320, 256) + successor_codebook (248320, 256) in per-row INT8 + FP16 scale
"""
import os
import json, struct, time
from pathlib import Path
import numpy as np
import torch
from safetensors.torch import load_file

DFLASH_DIR = Path(os.environ.get("QWEN4_DFLASH_DIR", "./Qwen4-35B-A3B-Dflash2"))
OUT_DIR = Path(os.environ.get("QWEN4_OUT_DIR", "./qwen4_assets"))


def align64(x: int) -> int:
    return (x + 63) & ~63


def pack_w4_i8mm(w_bf16: torch.Tensor):
    N, K = w_bf16.shape
    assert N % 8 == 0 and K % 128 == 0, f"Bad shape {(N, K)}"
    G = K // 128
    wf = w_bf16.float().view(N, G, 128)
    sc_f16 = (wf.abs().amax(dim=-1, keepdim=True) / 7.0).clamp(min=1e-8).to(torch.float16)
    sc = sc_f16.float()
    q = torch.round(wf / sc).clamp(-8, 7).to(torch.int8)
    dq = (q.float() * sc).view(N, K)
    cos = torch.nn.functional.cosine_similarity(w_bf16.float().flatten(), dq.flatten(), dim=0).item()

    q_np = q.numpy().reshape(N // 8, 8, G, 16, 8).transpose(0, 2, 3, 1, 4)
    u = (q_np.astype(np.int16) & 0xF).astype(np.uint8)
    r01 = u[:, :, :, 0:2, :].reshape(N // 8, G, 16, 16)
    r23 = u[:, :, :, 2:4, :].reshape(N // 8, G, 16, 16)
    r45 = u[:, :, :, 4:6, :].reshape(N // 8, G, 16, 16)
    r67 = u[:, :, :, 6:8, :].reshape(N // 8, G, 16, 16)
    p0 = r01 | (r23 << 4)
    p1 = r45 | (r67 << 4)
    packed = np.ascontiguousarray(np.concatenate([p0, p1], axis=-1).reshape(-1))
    sc_np = np.ascontiguousarray(sc_f16.squeeze(-1).numpy().reshape(N // 8, 8, G).transpose(0, 2, 1))
    return packed, sc_np, cos


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    st = load_file(str(DFLASH_DIR / "model.safetensors"))

    # 1. Pack all W4-I8MM matrices (47 matrices: fc + 5*9 layer mats + sel_proj)
    w4_spec = [("fc", "fc.weight"), ("sel_proj", "candidate_selector.hidden_projection.weight")]
    for l in range(5):
        for sname, kname in [
            (f"l{l}.q", f"layers.{l}.self_attn.q_proj.weight"),
            (f"l{l}.k", f"layers.{l}.self_attn.k_proj.weight"),
            (f"l{l}.v", f"layers.{l}.self_attn.v_proj.weight"),
            (f"l{l}.o", f"layers.{l}.self_attn.o_proj.weight"),
            (f"l{l}.aconv_p", f"layers.{l}.attention_conv.kernel_projection.weight"),
            (f"l{l}.mconv_p", f"layers.{l}.mlp_conv.kernel_projection.weight"),
            (f"l{l}.gate", f"layers.{l}.mlp.gate_proj.weight"),
            (f"l{l}.up", f"layers.{l}.mlp.up_proj.weight"),
            (f"l{l}.down", f"layers.{l}.mlp.down_proj.weight"),
        ]:
            w4_spec.append((sname, kname))

    # 2. Pack all FP32 small vectors/kernels (norms + base_kernels)
    f32_spec = [("hidden_norm", "hidden_norm.weight"), ("final_norm", "norm.weight")]
    for l in range(5):
        for sname, kname in [
            (f"l{l}.in_norm", f"layers.{l}.input_layernorm.weight"),
            (f"l{l}.post_norm", f"layers.{l}.post_attention_layernorm.weight"),
            (f"l{l}.q_norm", f"layers.{l}.self_attn.q_norm.weight"),
            (f"l{l}.k_norm", f"layers.{l}.self_attn.k_norm.weight"),
            (f"l{l}.aconv_b", f"layers.{l}.attention_conv.base_kernel"),
            (f"l{l}.mconv_b", f"layers.{l}.mlp_conv.base_kernel"),
        ]:
            f32_spec.append((sname, kname))

    hdr_sz = 128
    dir_sz = (len(w4_spec) + len(f32_spec)) * 64
    cur = align64(hdr_sz + dir_sz)
    entries = []
    blobs = []
    min_cos = 1.0
    for sname, kname in w4_spec:
        p, sc, cos = pack_w4_i8mm(st[kname])
        min_cos = min(min_cos, cos)
        N, K = st[kname].shape
        w_off = cur; cur = align64(w_off + p.nbytes)
        sc_off = cur; cur = align64(sc_off + sc.nbytes)
        entries.append((sname, N, K, w_off, sc_off, 1))  # kind=1: W4-I8MM
        blobs.append((w_off, p.tobytes()))
        blobs.append((sc_off, sc.tobytes()))
    for sname, kname in f32_spec:
        arr = np.ascontiguousarray(st[kname].float().numpy())
        d_off = cur; cur = align64(d_off + arr.nbytes)
        entries.append((sname, int(arr.size), 0, d_off, 0, 2))  # kind=2: FP32 raw
        blobs.append((d_off, arr.tobytes()))

    out_bin = OUT_DIR / "q4-dflash2-w4-i8mm.bin"
    with out_bin.open("wb") as f:
        hdr = struct.pack(
            "<16I5I",
            0x44463234,  # magic "DF24"
            1, 5, 2048, 6144, 16, 2, 128,
            5, 248077, 8, 128, 2, 16, len(w4_spec), len(f32_spec),
            19, 23, 27, 31, 35,
        ).ljust(hdr_sz, b"\x00")
        f.write(hdr)
        for sname, N, K, off0, off1, kind in entries:
            nb = sname.encode("ascii")[:31].ljust(32, b"\x00")
            f.write(struct.pack("<32s2I3Q", nb, N, K, off0, off1, kind))
        for off, b in blobs:
            f.seek(off); f.write(b)
        f.truncate(cur)
    print(f"Exported {out_bin.name} ({out_bin.stat().st_size/1048576:.2f} MiB, min_cos={min_cos:.5f}) in {time.time()-t0:.1f}s", flush=True)

    # 3. Export codebooks (predecessor & successor) in per-row INT8 + FP16 scale (~129 MB total, 0 MB heap mmap!)
    t1 = time.time()
    cb_bin = OUT_DIR / "q4-dflash2-codebooks.bin"
    with cb_bin.open("wb") as f:
        f.write(struct.pack("<4I", 0x44464342, 1, 248320, 256).ljust(64, b"\x00"))
        for kname in ("candidate_selector.predecessor_codebook", "candidate_selector.successor_codebook"):
            w = st[kname].float().numpy()  # [248320, 256]
            sc = np.maximum(np.max(np.abs(w), axis=-1, keepdims=True) / 127.0, 1e-7).astype(np.float16)
            q = np.clip(np.rint(w / sc.astype(np.float32)), -127.0, 127.0).astype(np.int8)
            # Pack 260 B/row (256 int8 + 2B fp16 scale + 2B pad -> 4-byte aligned!)
            blk = np.zeros((248320, 260), dtype=np.uint8)
            blk[:, :256] = q.view(np.uint8)
            blk[:, 256:258] = sc.view(np.uint8).reshape(248320, 2)
            f.write(blk.tobytes())
    print(f"Exported {cb_bin.name} ({cb_bin.stat().st_size/1048576:.2f} MiB) in {time.time()-t1:.1f}s", flush=True)


if __name__ == "__main__":
    main()
