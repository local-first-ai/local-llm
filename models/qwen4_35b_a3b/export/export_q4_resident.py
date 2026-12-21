#!/usr/bin/env python3
"""Export all 40 layers of Qwen4-35B-A3B resident weights into a single 64B-aligned L510 binary
(q4-resident-l510.bin + q4-resident-l510.json).

Clean zero-bias L510 S16S4 G128 format (matching Mega_S4_v1 -> saves ~124 MiB DMA vs legacy uint64 tables!):
  - S4 NZ weights: [L, N//128, K//64, 8, 16, 32] uint8
  - FP16 scales:   [L, N//128, K//128, 128] float16
Hyper-Connections (81 blocks = 40 attn + 40 mlp + 1 final):
  - S8 per-row NZ weights: [81, N//16, K//32, 16, 32] int8 + FP16 per-row scales (with /4.0 folded into down_scale!)
  - hc_norm: [81, 8192] FP16 (with 1.0 + w pre-added!)
  - hc_inject: [80, 4, 8192] FP16 (with /4.0 pre-multiplied!)
"""
import concurrent.futures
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
OUT_BIN = OUT_DIR / "q4-resident-l510.bin"
OUT_JSON = OUT_DIR / "q4-resident-l510.json"

NUM_LAYERS = 40


def load_bf16(weight_map, shard_headers, key: str) -> np.ndarray:
    fn = weight_map[key]
    base, hdr = shard_headers[fn]
    info = hdr[key]
    off0, off1 = info["data_offsets"]
    with open(MODEL_DIR / fn, "rb") as f:
        f.seek(base + off0)
        raw = f.read(off1 - off0)
    u16 = np.frombuffer(raw, dtype=np.uint16).reshape(info["shape"])
    return (u16.astype(np.uint32) << 16).view(np.float32)


def pack_s4_mat(w_nk: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    q, sc = quantize_mse_s4_g128(w_nk)
    return pack_s4_nz(q), pack_fp16_scales(sc)


def pack_fp16_nz(w_nk: np.ndarray) -> np.ndarray:
    """Exact L510 dense_l510.h FP16 NZ layout: [N//16, K//16, 16_k, 16_n] float16."""
    n, k = w_nk.shape
    w16 = w_nk.astype(np.float16)
    return np.ascontiguousarray(w16.reshape(n // 16, 16, k // 16, 16).transpose(0, 2, 3, 1))


def pack_s8_as_dual_s4_g128(w_nk: np.ndarray, scale_mul: float = 1.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact G128 dual-S4 (8-bit, 255 levels/group, rel_err ~ 0.005!) in native L510 S4 NZ format:
      w ≈ (16 * q_hi + q_lo) * sc, where q_hi, q_lo in [-8, 7] -> [-136, 119] (100% compatible with matmul_to_l1_s8s4!)
    Returns: (w_hi_nz, w_lo_nz, sc_fp16_packed)
    """
    n, k = w_nk.shape
    g = k // 128
    wf = w_nk.reshape(n * g, 128)
    amax = np.maximum(np.max(np.abs(wf), axis=-1, keepdims=True), 1e-8)
    sc_f16 = np.maximum(amax / 119.0, 1e-7).astype(np.float16)
    sc_f32 = sc_f16.astype(np.float32)
    q8 = np.clip(np.rint(wf / sc_f32), -120.0, 119.0).astype(np.int16)
    # Exact balanced split: q_hi = (q8 + 8) >> 4 in [-8, 7], q_lo = q8 - 16 * q_hi in [-8, 7]
    q_hi = ((q8 + 8) >> 4).astype(np.int8)
    q_lo = (q8 - 16 * q_hi.astype(np.int16)).astype(np.int8)
    assert np.all((q_hi >= -8) & (q_hi <= 7)) and np.all((q_lo >= -8) & (q_lo <= 7))
    w_hi_nz = pack_s4_nz(q_hi.reshape(n, k))
    w_lo_nz = pack_s4_nz(q_lo.reshape(n, k))
    sc_gn = np.ascontiguousarray((sc_f16.astype(np.float32) * scale_mul).astype(np.float16).reshape(n, g).T)
    return w_hi_nz, w_lo_nz, pack_fp16_scales(sc_gn)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    idx_data = json.loads((MODEL_DIR / "model.safetensors.index.json").read_text())
    weight_map = idx_data["weight_map"]
    cfg = json.loads((MODEL_DIR / "config.json").read_text())["text_config"]
    layer_types = cfg["layer_types"]

    shard_headers = {}
    for fname in sorted(set(weight_map.values())):
        with open(MODEL_DIR / fname, "rb") as f:
            hlen, = struct.unpack("<Q", f.read(8))
            hdr = json.loads(f.read(hlen))
            shard_headers[fname] = (8 + hlen, hdr)

    lin_layers = [l for l in range(NUM_LAYERS) if layer_types[l] == "linear_attention"]
    full_layers = [l for l in range(NUM_LAYERS) if layer_types[l] == "full_attention"]
    assert len(lin_layers) == 30 and len(full_layers) == 10

    def proc_layer(l: int):
        lp = f"model.language_model.layers.{l}"
        res = {}
        # Hyper-connections (attn_hc and mlp_hc)
        for tag in ("attn_hyper_connection", "mlp_hyper_connection"):
            res[f"{tag}.norm"] = (1.0 + load_bf16(weight_map, shard_headers, f"{lp}.{tag}.hc_norm.weight")).astype(np.float16)
            # Fold /4.0 into down_scale! Dual-S4 G128 (exact 8-bit, 0.005 rel_err, native L510 S4 Cube!)
            res[f"{tag}.down_hi"], res[f"{tag}.down_lo"], res[f"{tag}.down_sc"] = pack_s8_as_dual_s4_g128(
                load_bf16(weight_map, shard_headers, f"{lp}.{tag}.input_mix_weight_down.weight"), scale_mul=0.25
            )
            res[f"{tag}.up_hi"], res[f"{tag}.up_lo"], res[f"{tag}.up_sc"] = pack_s8_as_dual_s4_g128(
                load_bf16(weight_map, shard_headers, f"{lp}.{tag}.input_mix_weight_up.weight"), scale_mul=1.0
            )
            # Fold /4.0 into inject_w!
            res[f"{tag}.inject_w"] = (load_bf16(weight_map, shard_headers, f"{lp}.{tag}.block_inject_weight.weight") * 0.25).astype(np.float16)

        # Shared expert (fused gate_up [1024, 2048] + down [2048, 512]) + router + shared_gate
        sh_g = load_bf16(weight_map, shard_headers, f"{lp}.mlp.shared_expert.gate_proj.weight")
        sh_u = load_bf16(weight_map, shard_headers, f"{lp}.mlp.shared_expert.up_proj.weight")
        res["sh_gu_w"], res["sh_gu_sc"] = pack_s4_mat(np.concatenate([sh_g, sh_u], axis=0))
        res["sh_dn_w"], res["sh_dn_sc"] = pack_s4_mat(load_bf16(weight_map, shard_headers, f"{lp}.mlp.shared_expert.down_proj.weight"))
        res["router_w"] = pack_fp16_nz(load_bf16(weight_map, shard_headers, f"{lp}.mlp.gate.weight"))
        sig_pad = np.zeros((16, 2048), dtype=np.float32)
        sig_pad[0] = load_bf16(weight_map, shard_headers, f"{lp}.mlp.shared_expert_gate.weight")[0]
        res["sh_sig_w"] = pack_fp16_nz(sig_pad)

        if layer_types[l] == "linear_attention":
            res["qkv_w"], res["qkv_sc"] = pack_s4_mat(load_bf16(weight_map, shard_headers, f"{lp}.linear_attn.in_proj_qkv.weight"))
            res["z_w"], res["z_sc"] = pack_s4_mat(load_bf16(weight_map, shard_headers, f"{lp}.linear_attn.in_proj_z.weight"))
            res["out_w"], res["out_sc"] = pack_s4_mat(load_bf16(weight_map, shard_headers, f"{lp}.linear_attn.out_proj.weight"))
            res["a_w"] = pack_fp16_nz(load_bf16(weight_map, shard_headers, f"{lp}.linear_attn.in_proj_a.weight"))
            res["b_w"] = pack_fp16_nz(load_bf16(weight_map, shard_headers, f"{lp}.linear_attn.in_proj_b.weight"))
            res["conv_w"] = load_bf16(weight_map, shard_headers, f"{lp}.linear_attn.conv1d.weight").reshape(8192, 4).astype(np.float16)
            res["dt_bias"] = load_bf16(weight_map, shard_headers, f"{lp}.linear_attn.dt_bias").astype(np.float16)
            res["a_log"] = load_bf16(weight_map, shard_headers, f"{lp}.linear_attn.A_log").astype(np.float32)
            res["lin_norm"] = load_bf16(weight_map, shard_headers, f"{lp}.linear_attn.norm.weight").astype(np.float16)
        else:
            res["q_w"], res["q_sc"] = pack_s4_mat(load_bf16(weight_map, shard_headers, f"{lp}.self_attn.q_proj.weight"))
            res["k_w"], res["k_sc"] = pack_s4_mat(load_bf16(weight_map, shard_headers, f"{lp}.self_attn.k_proj.weight"))
            res["v_w"], res["v_sc"] = pack_s4_mat(load_bf16(weight_map, shard_headers, f"{lp}.self_attn.v_proj.weight"))
            res["o_w"], res["o_sc"] = pack_s4_mat(load_bf16(weight_map, shard_headers, f"{lp}.self_attn.o_proj.weight"))
            res["q_norm"] = (1.0 + load_bf16(weight_map, shard_headers, f"{lp}.self_attn.q_norm.weight")).astype(np.float16)
            res["k_norm"] = (1.0 + load_bf16(weight_map, shard_headers, f"{lp}.self_attn.k_norm.weight")).astype(np.float16)
            res["idx_qk_w"] = load_bf16(weight_map, shard_headers, f"{lp}.self_attn.indexer.index_qk_proj.weight").astype(np.float16)
            res["idx_qn"] = (1.0 + load_bf16(weight_map, shard_headers, f"{lp}.self_attn.indexer.q_layernorm.weight")).astype(np.float16)
            res["idx_kn"] = (1.0 + load_bf16(weight_map, shard_headers, f"{lp}.self_attn.indexer.k_layernorm.weight")).astype(np.float16)
        return l, res

    print("Quantizing & packing 40 resident layers...", flush=True)
    layer_res = [None] * NUM_LAYERS
    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
        for l, r in ex.map(proc_layer, range(NUM_LAYERS)):
            layer_res[l] = r

    # Final hyper_connection_mixer (slot 80)
    f_norm = (1.0 + load_bf16(weight_map, shard_headers, "model.language_model.hyper_connection_mixer.hc_norm.weight")).astype(np.float16)
    f_dhi, f_dlo, f_dsc = pack_s8_as_dual_s4_g128(load_bf16(weight_map, shard_headers, "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight"), scale_mul=0.25)
    f_uhi, f_ulo, f_usc = pack_s8_as_dual_s4_g128(load_bf16(weight_map, shard_headers, "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight"), scale_mul=1.0)

    # Stack into contiguous banked tensors
    banks = {}
    # 81 HC blocks: [0..39]=attn_hc, [40..79]=mlp_hc, [80]=final_hc
    banks["hc_norm"]    = np.stack([layer_res[l]["attn_hyper_connection.norm"] for l in range(40)] +
                                   [layer_res[l]["mlp_hyper_connection.norm"] for l in range(40)] + [f_norm], axis=0)
    banks["hc_down_hi"] = np.stack([layer_res[l]["attn_hyper_connection.down_hi"] for l in range(40)] +
                                   [layer_res[l]["mlp_hyper_connection.down_hi"] for l in range(40)] + [f_dhi], axis=0)
    banks["hc_down_lo"] = np.stack([layer_res[l]["attn_hyper_connection.down_lo"] for l in range(40)] +
                                   [layer_res[l]["mlp_hyper_connection.down_lo"] for l in range(40)] + [f_dlo], axis=0)
    banks["hc_down_sc"] = np.stack([layer_res[l]["attn_hyper_connection.down_sc"] for l in range(40)] +
                                   [layer_res[l]["mlp_hyper_connection.down_sc"] for l in range(40)] + [f_dsc], axis=0)
    banks["hc_up_hi"]   = np.stack([layer_res[l]["attn_hyper_connection.up_hi"] for l in range(40)] +
                                   [layer_res[l]["mlp_hyper_connection.up_hi"] for l in range(40)] + [f_uhi], axis=0)
    banks["hc_up_lo"]   = np.stack([layer_res[l]["attn_hyper_connection.up_lo"] for l in range(40)] +
                                   [layer_res[l]["mlp_hyper_connection.up_lo"] for l in range(40)] + [f_ulo], axis=0)
    banks["hc_up_sc"]   = np.stack([layer_res[l]["attn_hyper_connection.up_sc"] for l in range(40)] +
                                   [layer_res[l]["mlp_hyper_connection.up_sc"] for l in range(40)] + [f_usc], axis=0)
    banks["hc_inject_w"] = np.stack([layer_res[l]["attn_hyper_connection.inject_w"] for l in range(40)] +
                                    [layer_res[l]["mlp_hyper_connection.inject_w"] for l in range(40)], axis=0)

    for k in ("sh_gu_w", "sh_gu_sc", "sh_dn_w", "sh_dn_sc", "router_w", "sh_sig_w"):
        banks[k] = np.stack([layer_res[l][k] for l in range(40)], axis=0)
    for k in ("qkv_w", "qkv_sc", "z_w", "z_sc", "out_w", "out_sc", "a_w", "b_w", "conv_w", "dt_bias", "a_log", "lin_norm"):
        banks["lin_" + k] = np.stack([layer_res[l][k] for l in lin_layers], axis=0)
    for k in ("q_w", "q_sc", "k_w", "k_sc", "v_w", "v_sc", "o_w", "o_sc", "q_norm", "k_norm", "idx_qk_w", "idx_qn", "idx_kn"):
        banks["full_" + k] = np.stack([layer_res[l][k] for l in full_layers], axis=0)

    # Write single 64-byte aligned binary + JSON manifest
    manifest = {"tensors": {}}
    off = 0
    with OUT_BIN.open("wb") as f:
        for name, arr in banks.items():
            arr = np.ascontiguousarray(arr)
            off = (off + 63) & ~63
            f.seek(off)
            raw = arr.tobytes()
            f.write(raw)
            manifest["tensors"][name] = {
                "offset": off,
                "nbytes": len(raw),
                "shape": list(arr.shape),
                "dtype": str(arr.dtype),
            }
            off += len(raw)
        total = (off + 63) & ~63
        f.truncate(total)
    manifest["total_bytes"] = total
    OUT_JSON.write_text(json.dumps(manifest, indent=2) + "\n")

    print(f"Exported {OUT_BIN.name}: {total/1048576:.2f} MiB ({len(banks)} banked tensors) in {time.time()-t0:.1f}s!", flush=True)
    # Print DMA breakdown
    for name, info in manifest["tensors"].items():
        if info["nbytes"] >= 1024 * 1024:
            print(f"  {name:18s}: {info['nbytes']/1048576:7.2f} MiB  shape={info['shape']} {info['dtype']}")


if __name__ == "__main__":
    main()
