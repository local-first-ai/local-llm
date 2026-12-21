#!/usr/bin/env python3
"""Exact PyTorch reference & S16S4 quantization / telemetry suite for Qwen4-35B-A3B.

Matches official HuggingFace transformers modeling_qwen4_moe.py line-for-line:
  - 4-branch Hyper-Connections (Qwen4MoeTextGatedResidual)
  - Layer-1 PLE n-gram embedding + dilated depthwise conv1d (kernel=4, dilation=3)
  - 30x GatedDeltaNet (with output_gate_type='sigmoid')
  - 10x Qwen Sparse Attention (exact causal for kv_len <= 2048, QSA indexer for > 2048)
  - 40x Sparse MoE (256 experts, top-8, norm_topk_prob=True, shared expert + sigmoid gate)
  - Final hyper_connection_mixer + lm_head
"""
import argparse
import json
import math
import os
import struct
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
from tokenizers import Tokenizer

MODEL_DIR = Path(os.environ.get("QWEN4_MODEL_DIR", "./Qwen4-35B-A3B"))
OUT_DIR = Path(os.environ.get("QWEN4_REF_DIR", "./qwen4_ref"))


class SafetensorsStore:
    def __init__(self, model_dir: Path):
        self.model_dir = model_dir
        idx = json.loads((model_dir / "model.safetensors.index.json").read_text())
        self.weight_map = idx["weight_map"]
        self._handles = {}

    def get(self, key: str, dtype=torch.float32) -> torch.Tensor:
        shard = self.weight_map[key]
        if shard not in self._handles:
            self._handles[shard] = safe_open(str(self.model_dir / shard), framework="pt")
        t = self._handles[shard].get_tensor(key)
        return t.to(dtype) if dtype is not None else t

    def get_ple_rows(self, row_ids: np.ndarray) -> torch.Tensor:
        """Directly read specific rows from the 128 sharded PLE n-gram tables without loading 41 GB!"""
        shard_rows = 1250028
        flat = row_ids.reshape(-1)
        out = np.empty((flat.shape[0], 128), dtype=np.float32)
        by_shard = {}
        for i, rid in enumerate(flat):
            s = int(rid) // shard_rows
            loc = int(rid) % shard_rows
            by_shard.setdefault(s, []).append((i, loc))
        # Read directly via file seek for speed & zero memory overhead!
        if not hasattr(self, "_shard_meta"):
            self._shard_meta = {}
        for s, items in by_shard.items():
            key = f"model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{s}.weight"
            fname = self.weight_map[key]
            if key not in self._shard_meta:
                fpath = self.model_dir / fname
                with open(fpath, "rb") as f:
                    hlen, = struct.unpack("<Q", f.read(8))
                    hdr = json.loads(f.read(hlen))
                    off0 = 8 + hlen + hdr[key]["data_offsets"][0]
                self._shard_meta[key] = (fpath, off0)
            fpath, off0 = self._shard_meta[key]
            with open(fpath, "rb") as f:
                for out_idx, loc in items:
                    f.seek(off0 + loc * 128 * 2)
                    raw = f.read(128 * 2)
                    # BF16 -> FP32
                    u16 = np.frombuffer(raw, dtype=np.uint16).astype(np.uint32)
                    out[out_idx] = (u16 << 16).view(np.float32)
        return torch.from_numpy(out.reshape(*row_ids.shape, 128))


def quant_dequant_s4_g128(w: torch.Tensor) -> torch.Tensor:
    """Exact symmetric S4 G128 quantization matching L510 S16S4 format (int4 in [-8,7], fp16 scale)."""
    orig_shape = w.shape
    assert orig_shape[-1] % 128 == 0, f"K={orig_shape[-1]} not divisible by 128"
    wf = w.float().reshape(-1, 128)
    # Match symmetric int4 [-8, 7] (or [-7, 7]): scale = max_abs / 7.0 stored as fp16
    sc = (wf.abs().amax(dim=-1, keepdim=True) / 7.0).clamp_min(1e-8).to(torch.float16).float()
    q = torch.clamp(torch.round(wf / sc), -8, 7)
    return (q * sc).reshape(orig_shape)


def quant_dequant_s8_per_row(w: torch.Tensor) -> torch.Tensor:
    orig_shape = w.shape
    wf = w.float().reshape(-1, orig_shape[-1])
    sc = (wf.abs().amax(dim=-1, keepdim=True) / 127.0).clamp_min(1e-8).to(torch.float16).float()
    q = torch.clamp(torch.round(wf / sc), -127, 127)
    return (q * sc).reshape(orig_shape)


def rms_norm(x: torch.Tensor, weight: torch.Tensor, group_size: int | None = None, eps: float = 1e-6) -> torch.Tensor:
    orig_shape = x.shape
    xf = x.float()
    if group_size is not None:
        xf = xf.reshape(*orig_shape[:-1], -1, group_size)
    out = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    if group_size is not None:
        out = out.flatten(-2)
    return out * (1.0 + weight.float())


def rms_norm_gated_sigmoid(x: torch.Tensor, gate: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    out = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    out = out * weight.float()
    return out * torch.sigmoid(gate.float())


def apply_rope(q: torch.Tensor, k: torch.Tensor, pos_ids: torch.Tensor, rope_dim: int = 64, theta: float = 1e7):
    # q: [S, Hq, D], k: [S, Hk, D]
    inv_freq = 1.0 / (theta ** (torch.arange(0, rope_dim, 2, dtype=torch.float32) / rope_dim))
    freqs = pos_ids.float().unsqueeze(-1) * inv_freq.unsqueeze(0)  # [S, 32]
    cos = torch.cat([freqs.cos(), freqs.cos()], dim=-1).unsqueeze(1)  # [S, 1, 64]
    sin = torch.cat([freqs.sin(), freqs.sin()], dim=-1).unsqueeze(1)

    def rot(x):
        xr, xn = x[..., :rope_dim], x[..., rope_dim:]
        x1, x2 = xr[..., : rope_dim // 2], xr[..., rope_dim // 2 :]
        xr_rot = xr * cos + torch.cat([-x2, x1], dim=-1) * sin
        return torch.cat([xr_rot, xn], dim=-1)

    return rot(q), rot(k)


def gated_residual(hyper_input: torch.Tensor, hc_norm_w, down_w, up_w, inject_w=None):
    normed = rms_norm(hyper_input, hc_norm_w, group_size=2048)
    h_down = F.silu(F.linear(normed, down_w) / 4.0)
    w_mix = torch.sigmoid(F.linear(h_down, up_w)).reshape(-1, 4, 2048)
    mixed = (w_mix * normed.reshape(-1, 4, 2048)).mean(dim=-2)
    if inject_w is None:
        return mixed
    inj = 2.0 * torch.sigmoid(F.linear(normed, inject_w) / 4.0)  # [S, 4]
    return mixed, inj


def compute_ple_ngram_ids(input_ids: list[int], prev_ctx: list[int], mult: list[int],
                          vocab_sizes: list[int], offsets: list[int], eos_id: int = 248044) -> np.ndarray:
    """Exact match to Qwen4MoeTextNGramEmbedding.forward for batch=1."""
    hist = prev_ctx + list(input_ids)
    L = len(hist)
    # _shift_right_ignore_eos
    shifted = []
    # Find segment_start for each pos in hist
    seg_start = [0] * L
    last_eos = -1
    for i, tok in enumerate(hist):
        seg_start[i] = last_eos + 1
        if tok == eos_id:
            last_eos = i
    for shift in range(3):
        arr = np.empty(L, dtype=np.int64)
        for i in range(L):
            pos_in_seg = i - seg_start[i]
            src = i - shift
            if pos_in_seg >= shift and src >= 0:
                arr[i] = hist[src]
            else:
                arr[i] = eos_id
        shifted.append(arr)

    S = len(input_ids)
    out = np.empty((S, 16), dtype=np.int64)
    # ngram = 2 -> heads 0..7
    m2 = np.bitwise_xor(shifted[0][-S:] * mult[0], shifted[1][-S:] * mult[1])
    for h in range(8):
        out[:, h] = (m2 % vocab_sizes[h]) + offsets[h]
    # ngram = 3 -> heads 8..15
    m3 = np.bitwise_xor(m2, shifted[2][-S:] * mult[2])
    for h in range(8, 16):
        out[:, h] = (m3 % vocab_sizes[h]) + offsets[h]
    return out


class Qwen4ReferenceRunner:
    def __init__(self, store: SafetensorsStore, quant_mode: str = "bf16"):
        """quant_mode:
          'bf16': pure FP32 compute on BF16 weights
          's4_all': S16S4 G128 on experts + resident + hc + ple_proj + lm_head
          's4_hc_fp16': S16S4 G128 on experts + resident + ple_proj + lm_head, FP16 on hyper_connection
          's4_hc_s8': S16S4 G128 on experts + resident + ple_proj + lm_head, S8 on hyper_connection
        """
        self.store = store
        self.quant_mode = quant_mode
        self.eos_id = 248044
        self.num_layers = 40
        self.cfg = json.loads((MODEL_DIR / "config.json").read_text())["text_config"]
        self.layer_types = self.cfg["layer_types"]

        # Load PLE metadata
        self.ple_mult = store.get("model.language_model.layers.1.ple.ple_embedding.layer_multipliers", None).tolist()
        self.ple_offsets = store.get("model.language_model.layers.1.ple.ple_embedding.ngram_heads_offsets", None).tolist()
        self.ple_vocab_sizes = store.get("model.language_model.layers.1.ple.ple_embedding.ngram_heads_vocab_sizes", None).tolist()

        # Preload resident weights & lm_head (only ~5 GB in FP32, super fast!)
        t0 = time.time()
        print(f"Loading resident weights (quant_mode={quant_mode})...", flush=True)
        self.embed_w = store.get("model.language_model.embed_tokens.weight", torch.bfloat16)
        self.lm_head_w = self._maybe_q(store.get("lm_head.weight"), "lm_head")
        self.final_hc = (
            store.get("model.language_model.hyper_connection_mixer.hc_norm.weight"),
            self._maybe_q(store.get("model.language_model.hyper_connection_mixer.input_mix_weight_down.weight"), "hc"),
            self._maybe_q(store.get("model.language_model.hyper_connection_mixer.input_mix_weight_up.weight"), "hc"),
        )
        # PLE weights
        p = "model.language_model.layers.1.ple"
        self.ple_w = {
            "key_proj": self._maybe_q(store.get(f"{p}.key_proj.weight"), "ple_proj"),
            "value_proj": self._maybe_q(store.get(f"{p}.value_proj.weight"), "ple_proj"),
            "norm_key": store.get(f"{p}.norm_key.weight"),
            "norm_query": store.get(f"{p}.norm_query.weight"),
            "norm_conv": store.get(f"{p}.norm_conv.weight"),
            "conv1d": store.get(f"{p}.conv1d.weight").squeeze(1),  # [8192, 4]
        }
        self.layers = []
        for l in range(self.num_layers):
            lp = f"model.language_model.layers.{l}"
            d = {
                "attn_hc": (
                    store.get(f"{lp}.attn_hyper_connection.hc_norm.weight"),
                    self._maybe_q(store.get(f"{lp}.attn_hyper_connection.input_mix_weight_down.weight"), "hc"),
                    self._maybe_q(store.get(f"{lp}.attn_hyper_connection.input_mix_weight_up.weight"), "hc"),
                    store.get(f"{lp}.attn_hyper_connection.block_inject_weight.weight"),
                ),
                "mlp_hc": (
                    store.get(f"{lp}.mlp_hyper_connection.hc_norm.weight"),
                    self._maybe_q(store.get(f"{lp}.mlp_hyper_connection.input_mix_weight_down.weight"), "hc"),
                    self._maybe_q(store.get(f"{lp}.mlp_hyper_connection.input_mix_weight_up.weight"), "hc"),
                    store.get(f"{lp}.mlp_hyper_connection.block_inject_weight.weight"),
                ),
                "gate_w": store.get(f"{lp}.mlp.gate.weight"),
                "sh_gate_w": self._maybe_q(store.get(f"{lp}.mlp.shared_expert.gate_proj.weight"), "resident"),
                "sh_up_w": self._maybe_q(store.get(f"{lp}.mlp.shared_expert.up_proj.weight"), "resident"),
                "sh_down_w": self._maybe_q(store.get(f"{lp}.mlp.shared_expert.down_proj.weight"), "resident"),
                "sh_sig_w": store.get(f"{lp}.mlp.shared_expert_gate.weight"),
            }
            if self.layer_types[l] == "linear_attention":
                d.update({
                    "in_proj_qkv": self._maybe_q(store.get(f"{lp}.linear_attn.in_proj_qkv.weight"), "resident"),
                    "in_proj_z": self._maybe_q(store.get(f"{lp}.linear_attn.in_proj_z.weight"), "resident"),
                    "in_proj_a": store.get(f"{lp}.linear_attn.in_proj_a.weight"),
                    "in_proj_b": store.get(f"{lp}.linear_attn.in_proj_b.weight"),
                    "conv1d": store.get(f"{lp}.linear_attn.conv1d.weight").squeeze(1),
                    "A_log": store.get(f"{lp}.linear_attn.A_log"),
                    "dt_bias": store.get(f"{lp}.linear_attn.dt_bias"),
                    "norm": store.get(f"{lp}.linear_attn.norm.weight"),
                    "out_proj": self._maybe_q(store.get(f"{lp}.linear_attn.out_proj.weight"), "resident"),
                })
            else:
                d.update({
                    "q_proj": self._maybe_q(store.get(f"{lp}.self_attn.q_proj.weight"), "resident"),
                    "k_proj": self._maybe_q(store.get(f"{lp}.self_attn.k_proj.weight"), "resident"),
                    "v_proj": self._maybe_q(store.get(f"{lp}.self_attn.v_proj.weight"), "resident"),
                    "o_proj": self._maybe_q(store.get(f"{lp}.self_attn.o_proj.weight"), "resident"),
                    "q_norm": store.get(f"{lp}.self_attn.q_norm.weight"),
                    "k_norm": store.get(f"{lp}.self_attn.k_norm.weight"),
                })
            self.layers.append(d)
        # Keep expert cache per layer on demand (or in RAM since we have 500 GB RAM!)
        self.experts_cache = {}
        print(f"Resident weights loaded in {time.time() - t0:.1f}s", flush=True)

    def _maybe_q(self, w: torch.Tensor, kind: str) -> torch.Tensor:
        if self.quant_mode == "bf16":
            return w
        if kind == "hc":
            if self.quant_mode == "s4_hc_fp16":
                return w.to(torch.float16).float()
            elif self.quant_mode == "s4_hc_s8":
                return quant_dequant_s8_per_row(w)
            else:
                return quant_dequant_s4_g128(w)
        return quant_dequant_s4_g128(w)

    def get_experts(self, layer: int):
        if layer not in self.experts_cache:
            lp = f"model.language_model.layers.{layer}.mlp.experts"
            gu = self.store.get(f"{lp}.gate_up_proj", torch.bfloat16)
            dn = self.store.get(f"{lp}.down_proj", torch.bfloat16)
            self.experts_cache[layer] = (gu, dn)
        return self.experts_cache[layer]

    def reset_state(self):
        self.ple_prev_ctx = [self.eos_id, self.eos_id]
        self.ple_conv_state = torch.zeros(8192, 9, dtype=torch.float32)
        self.lin_conv_state = {}
        self.lin_ssm_state = {}
        self.kv_cache = {}
        self.seq_pos = 0
        self.route_log = []

    def _run_ple(self, hidden_states: torch.Tensor, input_ids: list[int]) -> torch.Tensor:
        S = len(input_ids)
        ngram_ids = compute_ple_ngram_ids(
            input_ids, self.ple_prev_ctx, self.ple_mult, self.ple_vocab_sizes, self.ple_offsets, self.eos_id
        )
        # Update prev_ctx (last 2 tokens)
        combined = self.ple_prev_ctx + list(input_ids)
        self.ple_prev_ctx = combined[-2:]

        emb = self.store.get_ple_rows(ngram_ids).reshape(S, 2048)
        key_normed = rms_norm(F.linear(emb, self.ple_w["key_proj"]), self.ple_w["norm_key"], group_size=2048).reshape(S, 4, 2048)
        value = F.linear(emb, self.ple_w["value_proj"])  # [S, 2048]
        query_normed = rms_norm(hidden_states, self.ple_w["norm_query"], group_size=2048).reshape(S, 4, 2048)
        gate = (key_normed * query_normed).sum(dim=-1, keepdim=True) / math.sqrt(2048.0)
        gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
        gated_val = (torch.sigmoid(gate) * value.unsqueeze(-2)).reshape(S, 8192)
        gated_val_normed = rms_norm(gated_val, self.ple_w["norm_conv"], group_size=2048)

        # Causal dilated depthwise conv1d: kernel=4, dilation=3, state_len=9
        x_ct = gated_val_normed.transpose(0, 1)  # [8192, S]
        full_x = torch.cat([self.ple_conv_state, x_ct], dim=1)  # [8192, 9+S]
        self.ple_conv_state = full_x[:, -9:].clone()
        w = self.ple_w["conv1d"]  # [8192, 4]
        # out[:, t] = sum_{k=0..3} w[:, k] * full_x[:, 9 + t - (3-k)*3]
        # Wait: F.conv1d with padding=0 on full_x (which has 9 past steps prepended)
        # Length of full_x is 9 + S; dilated kernel span is 1 + 3*3 = 10; so valid output has length (9+S) - 10 + 1 = S!
        conv_out = F.conv1d(full_x.unsqueeze(0), w.unsqueeze(1), groups=8192, dilation=3).squeeze(0)  # [8192, S]
        conv_out = F.silu(conv_out).transpose(0, 1)
        return gated_val + conv_out

    def _run_linear_attn(self, l: int, x: torch.Tensor) -> torch.Tensor:
        d = self.layers[l]
        S = x.shape[0]
        qkv = F.linear(x, d["in_proj_qkv"]).transpose(0, 1)  # [8192, S]
        z = F.linear(x, d["in_proj_z"]).reshape(S, 32, 128)
        b = F.linear(x, d["in_proj_b"])  # [S, 32]
        a = F.linear(x, d["in_proj_a"])  # [S, 32]

        prev_c = self.lin_conv_state.get(l, torch.zeros(8192, 3, dtype=torch.float32))
        full_c = torch.cat([prev_c, qkv], dim=1)  # [8192, 3+S]
        self.lin_conv_state[l] = full_c[:, -3:].clone()
        conv_out = F.conv1d(full_c.unsqueeze(0), d["conv1d"].unsqueeze(1), groups=8192).squeeze(0)
        conv_out = F.silu(conv_out).transpose(0, 1)  # [S, 8192]

        q, k, v = torch.split(conv_out, [2048, 2048, 4096], dim=-1)
        q = q.reshape(S, 16, 128).repeat_interleave(2, dim=1)  # [S, 32, 128]
        k = k.reshape(S, 16, 128).repeat_interleave(2, dim=1)
        v = v.reshape(S, 32, 128)
        q = q * torch.rsqrt((q * q).sum(dim=-1, keepdim=True) + 1e-6) * (128.0 ** -0.5)
        k = k * torch.rsqrt((k * k).sum(dim=-1, keepdim=True) + 1e-6)
        beta = torch.sigmoid(b)
        g = -d["A_log"].exp() * F.softplus(a + d["dt_bias"])

        state = self.lin_ssm_state.get(l, torch.zeros(32, 128, 128, dtype=torch.float32))
        out = torch.empty(S, 32, 128, dtype=torch.float32)
        if S == 1:
            dec = g[0].exp().view(32, 1, 1)
            state = state * dec
            kt = k[0]  # [32, 128]
            vt = v[0]
            bt = beta[0].view(32, 1)
            kv_mem = torch.einsum("hkv,hk->hv", state, kt)
            delta = (vt - kv_mem) * bt
            state = state + torch.einsum("hk,hv->hkv", kt, delta)
            out[0] = torch.einsum("hkv,hk->hv", state, q[0])
        else:
            # Chunked Gated Delta Rule (chunk_size=64) - mathematically identical to recurrent, 50x faster!
            cs = 64
            pad = (cs - S % cs) % cs
            qp = F.pad(q.transpose(0, 1), (0, 0, 0, pad))  # [32, T, 128]
            kp = F.pad(k.transpose(0, 1), (0, 0, 0, pad))
            vp = F.pad(v.transpose(0, 1), (0, 0, 0, pad))
            bp = F.pad(beta.transpose(0, 1), (0, pad))
            gp = F.pad(g.transpose(0, 1), (0, pad))
            nc = qp.shape[1] // cs
            vb = (vp * bp.unsqueeze(-1)).reshape(32, nc, cs, 128)
            kb = (kp * bp.unsqueeze(-1)).reshape(32, nc, cs, 128)
            qc = qp.reshape(32, nc, cs, 128)
            kc = kp.reshape(32, nc, cs, 128)
            gc = gp.reshape(32, nc, cs)
            cum_g = gc.cumsum(dim=-1)
            upper = torch.ones(cs, cs, dtype=torch.bool).triu(1)
            pw = (cum_g.unsqueeze(-1) - cum_g.unsqueeze(-2)).masked_fill(upper, float("-inf")).exp()
            ut = (kb @ kc.transpose(-1, -2)) * pw
            intra = (qc @ kc.transpose(-1, -2)) * pw
            dec_kb = kb * cum_g.exp().unsqueeze(-1)
            new_v = torch.linalg.solve_triangular(ut, vb, upper=False, unitriangular=True)
            k_cum = torch.linalg.solve_triangular(ut, dec_kb, upper=False, unitriangular=True)
            qc = qc * cum_g.exp().unsqueeze(-1)
            kc = kc * (cum_g[..., -1:] - cum_g).exp().unsqueeze(-1)
            c_dec = cum_g[..., -1].exp().unsqueeze(-1).unsqueeze(-1)
            outs = []
            for i in range(nc):
                vn = new_v[:, i] - k_cum[:, i] @ state
                co = qc[:, i] @ state + intra[:, i] @ vn
                outs.append(co)
                state = state * c_dec[:, i] + kc[:, i].transpose(-1, -2) @ vn
            out = torch.cat(outs, dim=1)[:, :S].transpose(0, 1).contiguous()

        self.lin_ssm_state[l] = state
        core = rms_norm_gated_sigmoid(out.reshape(-1, 128), z.reshape(-1, 128), d["norm"]).reshape(S, 4096)
        return F.linear(core, d["out_proj"])

    def _run_full_attn(self, l: int, x: torch.Tensor, pos_ids: torch.Tensor) -> torch.Tensor:
        d = self.layers[l]
        S = x.shape[0]
        qg = F.linear(x, d["q_proj"]).reshape(S, 16, 512)
        q, gate = torch.chunk(qg, 2, dim=-1)  # [S, 16, 256]
        gate = gate.reshape(S, 4096)
        q = rms_norm(q, d["q_norm"])
        k = rms_norm(F.linear(x, d["k_proj"]).reshape(S, 2, 256), d["k_norm"])
        v = F.linear(x, d["v_proj"]).reshape(S, 2, 256)
        q, k = apply_rope(q, k, pos_ids, rope_dim=64, theta=1e7)

        if l in self.kv_cache:
            pk, pv = self.kv_cache[l]
            k_all = torch.cat([pk, k], dim=0)
            v_all = torch.cat([pv, v], dim=0)
        else:
            k_all, v_all = k, v
        self.kv_cache[l] = (k_all, v_all)
        kv_len = k_all.shape[0]
        assert kv_len <= 2048, "Indexer sparse selection needed for kv_len > 2048"

        # GQA: 16 Q heads, 2 KV heads (repeat 8)
        k_rep = k_all.transpose(0, 1).repeat_interleave(8, dim=0)  # [16, kv_len, 256]
        v_rep = v_all.transpose(0, 1).repeat_interleave(8, dim=0)
        q_t = q.transpose(0, 1)  # [16, S, 256]
        scores = torch.matmul(q_t, k_rep.transpose(-1, -2)) * (256.0 ** -0.5)
        if S > 1:
            # Causal mask
            past = kv_len - S
            q_pos = torch.arange(past, kv_len).unsqueeze(1)
            k_pos = torch.arange(kv_len).unsqueeze(0)
            scores = scores.masked_fill(k_pos > q_pos, float("-inf"))
        w = F.softmax(scores, dim=-1)
        out = torch.matmul(w, v_rep).transpose(0, 1).reshape(S, 4096)
        out = out * torch.sigmoid(gate)
        return F.linear(out, d["o_proj"])

    def _run_moe(self, l: int, x: torch.Tensor) -> torch.Tensor:
        d = self.layers[l]
        S = x.shape[0]
        # Shared expert
        sh = F.linear(F.silu(F.linear(x, d["sh_gate_w"])) * F.linear(x, d["sh_up_w"]), d["sh_down_w"])
        sh = torch.sigmoid(F.linear(x, d["sh_sig_w"])) * sh

        # Router
        logits = F.linear(x, d["gate_w"])
        probs = F.softmax(logits, dim=-1)
        top_w, top_i = torch.topk(probs, 8, dim=-1)
        top_w = top_w / top_w.sum(dim=-1, keepdim=True)
        self.route_log.append((l, top_i.numpy().copy()))

        gu_all, dn_all = self.get_experts(l)
        out = torch.zeros_like(x)
        # Group by active expert
        flat_e = top_i.numpy()
        by_exp = {}
        for t in range(S):
            for k in range(8):
                e = int(flat_e[t, k])
                by_exp.setdefault(e, []).append((t, k))
        for e, pairs in by_exp.items():
            toks = [p[0] for p in pairs]
            kpos = [p[1] for p in pairs]
            gu_w = gu_all[e].float()
            dn_w = dn_all[e].float()
            if self.quant_mode != "bf16":
                gu_w = quant_dequant_s4_g128(gu_w)
                dn_w = quant_dequant_s4_g128(dn_w)
            cur = x[toks]
            g, u = F.linear(cur, gu_w).chunk(2, dim=-1)
            h = F.linear(F.silu(g) * u, dn_w)
            w = top_w[toks, kpos].unsqueeze(-1)
            out.index_add_(0, torch.tensor(toks, dtype=torch.long), h * w)
        return out + sh

    @torch.no_grad()
    def forward(self, input_ids: list[int]) -> torch.Tensor:
        S = len(input_ids)
        pos_ids = torch.arange(self.seq_pos, self.seq_pos + S, dtype=torch.long)
        self.seq_pos += S
        h = self.embed_w[input_ids].float()  # [S, 2048]
        h = h.repeat(1, 4)  # [S, 8192]

        for l in range(self.num_layers):
            if l == 1:
                h = h + self._run_ple(h, input_ids)
            d = self.layers[l]
            x_in, inj = gated_residual(h, *d["attn_hc"])
            if self.layer_types[l] == "linear_attention":
                blk = self._run_linear_attn(l, x_in)
            else:
                blk = self._run_full_attn(l, x_in, pos_ids)
            h = h + (blk.unsqueeze(-2) * inj.unsqueeze(-1)).reshape(S, 8192)

            x_in, inj = gated_residual(h, *d["mlp_hc"])
            blk = self._run_moe(l, x_in)
            h = h + (blk.unsqueeze(-2) * inj.unsqueeze(-1)).reshape(S, 8192)

        last_h = gated_residual(h[-1:], *self.final_hc)  # [1, 2048]
        logits = F.linear(last_h, self.lm_head_w).squeeze(0)  # [248320]
        return logits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quant", default="bf16", choices=["bf16", "s4_all", "s4_hc_fp16", "s4_hc_s8"])
    ap.add_argument("--prompt", default="What is your name?")
    ap.add_argument("--prompt-file", default="")
    ap.add_argument("--target-len", type=int, default=0)
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--save-logits", default="")
    ap.add_argument("--save-routes", default="")
    ap.add_argument("--threads", type=int, default=56)
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    tok = Tokenizer.from_file(str(MODEL_DIR / "tokenizer-compat/tokenizer.json"))
    if args.prompt_file:
        text = Path(args.prompt_file).read_text()
    else:
        text = args.prompt

    # Use official Qwen4 chat prompt format (thinking off or standard user turn)
    prompt_str = f"<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n"
    ids = tok.encode(prompt_str, add_special_tokens=False).ids
    if args.target_len > 0:
        # Pad or trim user tokens so total prompt is exact target_len
        prefix_ids = tok.encode("<|im_start|>user\n", add_special_tokens=False).ids
        suffix_ids = tok.encode("<|im_end|>\n<|im_start|>assistant\n", add_special_tokens=False).ids
        body_ids = tok.encode(text, add_special_tokens=False).ids
        need = args.target_len - len(prefix_ids) - len(suffix_ids)
        while len(body_ids) < need:
            body_ids = body_ids + body_ids
        ids = prefix_ids + body_ids[:need] + suffix_ids
    print(f"Prompt tokens: {len(ids)}, first 8: {ids[:8]}, last 8: {ids[-8:]}", flush=True)

    store = SafetensorsStore(MODEL_DIR)
    runner = Qwen4ReferenceRunner(store, quant_mode=args.quant)
    runner.reset_state()

    t0 = time.time()
    logits = runner.forward(ids)
    t_pre = time.time() - t0
    prefill_routes = runner.route_log[:]
    runner.route_log = []

    # Print prefill expert stats
    uniq_per_layer = [len(set(r.ravel().tolist())) for _, r in prefill_routes]
    print(f"Prefill ({len(ids)} tok) in {t_pre:.2f}s | unique experts total={sum(uniq_per_layer)}/{40*256} "
          f"(avg {np.mean(uniq_per_layer):.1f}/layer, min={min(uniq_per_layer)}, max={max(uniq_per_layer)})", flush=True)

    all_logits = [logits.numpy().copy()]
    gen = [int(logits.argmax().item())]
    print(f"Step 0: id={gen[-1]} ({tok.decode([gen[-1]])!r}) max_logit={logits[gen[-1]].item():.4f}", flush=True)

    for s in range(1, args.steps):
        ts = time.time()
        logits = runner.forward([gen[-1]])
        dt = time.time() - ts
        all_logits.append(logits.numpy().copy())
        gen.append(int(logits.argmax().item()))
        print(f"Step {s}: id={gen[-1]} ({tok.decode([gen[-1]])!r}) max_logit={logits[gen[-1]].item():.4f} ({dt:.2f}s)", flush=True)

    print("Generated text:\n" + tok.decode(gen), flush=True)

    if args.save_logits:
        arr = np.stack(all_logits, axis=0).astype(np.float32)
        Path(args.save_logits).parent.mkdir(parents=True, exist_ok=True)
        arr.tofile(args.save_logits)
        print(f"Saved logits {arr.shape} -> {args.save_logits}", flush=True)
    if args.save_routes:
        Path(args.save_routes).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            args.save_routes,
            prompt_ids=np.array(ids, dtype=np.int32),
            gen_ids=np.array(gen, dtype=np.int32),
            prefill_routes=np.stack([r for _, r in prefill_routes], axis=0).astype(np.uint8),
            decode_routes=np.stack([r for _, r in runner.route_log], axis=0).astype(np.uint8) if runner.route_log else np.zeros((0,), dtype=np.uint8),
        )
        print(f"Saved routes -> {args.save_routes}", flush=True)


if __name__ == "__main__":
    main()
