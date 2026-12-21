#!/usr/bin/env python3
"""Wave 5 Strictly-General Joint Local-Greedy + Top-64 KL QAT v2 for Qwen4-35B-A3B-Dflash2 (8x V100).

Upgrades over QAT v1:
  1. Exact phone-matched per-slot S8 fc quantization + W4-G128 STE + INT8 codebooks.
  2. Up to 60 general prefill chunks (Python/C++/Docs) and 54 diverse general
     on-policy 4-bit Qwen4 decode trajectories (112 tokens each: Python/C++/code review/math/STEM/chat/short Q&A).
  3. Top-64 exact 4-bit Qwen4 soft KL distillation + 1-hot unary CE + Joint Local-Greedy CandidateSelector CE
     (unfreezes candidate_selector.hidden_projection alongside fc + 5 layers + norms!).
  4. Selects best checkpoint strictly on 6 unseen general validation chats using official Local Greedy B=6 avg_AL!
  5. Exports directly to <QWEN4_OUT_DIR>/q4-dflash2-qat-v2-w4-i8mm.bin.
"""
import glob, math, os, random, struct, sys, time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_q4_predictors_v2 as base

MODEL_DIR = Path(os.environ.get("QWEN4_MODEL_DIR", "./Qwen4-35B-A3B"))
DFLASH_DIR = Path(os.environ.get("QWEN4_DFLASH_DIR", "./Qwen4-35B-A3B-Dflash2"))
OUT_DIR = Path(os.environ.get("QWEN4_OUT_DIR", "./qwen4_assets"))
WORK_DIR = Path(os.environ.get("QWEN4_WORK_DIR", "./work/dflash2_qat_v2"))


def pack_w4_i8mm(w_t: torch.Tensor):
    N, K = w_t.shape
    assert N % 8 == 0 and K % 128 == 0, f"Bad shape {(N, K)}"
    G = K // 128
    wf = w_t.float().view(N, G, 128)
    sc_f16 = (wf.abs().amax(dim=-1, keepdim=True) / 7.0).clamp(min=1e-8).to(torch.float16)
    sc = sc_f16.float()
    q = torch.round(wf / sc).clamp(-8, 7).to(torch.int8)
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
    return packed, sc_np


def export_df24(st: dict, out_bin: Path):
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

    def align64(x): return (x + 63) & ~63
    hdr_sz = 128
    cur = align64(hdr_sz + (len(w4_spec) + len(f32_spec)) * 64)
    entries, blobs = [], []
    for sname, kname in w4_spec:
        p, sc = pack_w4_i8mm(st[kname].cpu())
        N, K = st[kname].shape
        w_off = cur; cur = align64(w_off + p.nbytes)
        sc_off = cur; cur = align64(sc_off + sc.nbytes)
        entries.append((sname, N, K, w_off, sc_off, 1))
        blobs.append((w_off, p.tobytes())); blobs.append((sc_off, sc.tobytes()))
    for sname, kname in f32_spec:
        arr = np.ascontiguousarray(st[kname].float().cpu().numpy())
        d_off = cur; cur = align64(d_off + arr.nbytes)
        entries.append((sname, int(arr.size), 0, d_off, 0, 2))
        blobs.append((d_off, arr.tobytes()))

    with out_bin.open("wb") as f:
        hdr = struct.pack(
            "<16I5I", 0x44463234, 1, 5, 2048, 6144, 16, 2, 128,
            5, 248077, 8, 128, 2, 16, len(w4_spec), len(f32_spec),
            19, 23, 27, 31, 35,
        ).ljust(hdr_sz, b"\x00")
        f.write(hdr)
        for sname, N, K, off0, off1, kind in entries:
            f.write(struct.pack("<32s2I3Q", sname.encode("ascii")[:31].ljust(32, b"\x00"), N, K, off0, off1, kind))
        for off, b in blobs:
            f.seek(off); f.write(b)
        f.truncate(cur)
    print(f"[Export] Wrote {out_bin} ({out_bin.stat().st_size / 1048576:.2f} MiB)!", flush=True)


def gather_general_data_v2(tok: Tokenizer, chunk_len: int = 512):
    """60 general code/doc prefill chunks + 54 diverse general train chats + 6 unseen general val chats!"""
    chunks, base_tr, base_val = base.gather_general_data(tok, chunk_len=chunk_len)
    extra_train_topics = [
        # More Python/systems code review, debugging, async, typing, data structures
        "Write a Python asyncio producer-consumer worker pool with graceful shutdown, bounded queues, and backpressure.",
        "Explain Python's GIL, multiprocessing vs threading, and how asyncio event loops multiplex socket I/O with epoll.",
        "Implement a thread-safe token bucket rate limiter in Python with monotonic clocks and unit test edge cases.",
        "Review a Python parser that recursively walks an AST and explain how to eliminate stack overflow using an explicit stack.",
        "Write a Python class implementing a trie with prefix search, autocomplete ranking, and memory-efficient __slots__.",
        "Implement A* pathfinding on a 2D weighted grid in Python using heapq and compare Euclidean vs Manhattan heuristics.",
        "Explain how Python's dict hash table handles open addressing, compact key tables, and collision probing.",
        "Write a clean Python generator pipeline to stream-parse gigabyte NDJSON logs and aggregate error rates per service.",
        "Implement union-find (disjoint set union) with path compression and union by rank in Python to detect graph cycles.",
        "Compare Rust ownership/borrowing, C++ RAII smart pointers, and Go tracing garbage collection for low-latency services.",
        "Write a C++20 coroutine or state machine to parse HTTP/1.1 chunked transfer encoding incrementally.",
        "Explain how SIMD vectorization (ARM NEON / I8MM) accelerates quantized int4 matrix multiplication on mobile CPUs.",
        # More STEM, physics, biology, math, summaries, short Q&A
        "Explain the differences between mitosis and meiosis, including crossing over and independent assortment.",
        "Derive the Maxwell-Boltzmann speed distribution qualitatively and compare mean, RMS, and most probable molecular speeds.",
        "Explain how superconducting qubits (transmons) work, why dilution refrigerators cool them to ~15 mK, and what T1/T2 times measure.",
        "Summarize the key trade-offs between hydroelectric, nuclear fission, solar PV, and grid-scale battery storage.",
        "Explain how Doppler radar measures wind velocity and detects mesocyclone rotation inside supercell thunderstorms.",
        "Derive Euler's formula e^(i*theta) = cos(theta) + i*sin(theta) using Taylor series and explain its geometric meaning.",
        "Explain how enzymes lower activation energy without shifting thermodynamic equilibrium, and compare competitive vs allosteric inhibition.",
        "Describe how ocean thermohaline circulation transports heat globally and how freshwater melt affects deep water formation.",
        "Explain the CAP theorem and PACELC theorem with concrete examples from PostgreSQL, Cassandra, and DynamoDB.",
        "Describe how solid-state NAND flash (TLC/QLC) works, including wear leveling, garbage collection, and write amplification.",
        "Explain the photoelectric effect, why classical wave theory failed to predict a cutoff frequency, and how Planck's constant enters.",
        "Give a brief 3-sentence explanation of why the sky is blue during the day and red at sunset.",
        "What is the capital of Japan and what are three major landmarks in the city?",
        "How do you convert Celsius to Fahrenheit? Show the formula and convert 25 degrees Celsius.",
        "Explain in one short paragraph what an API gateway does in a microservices architecture.",
        "List five common Git commands used during feature branch development and briefly explain each.",
    ]
    extra_val_topics = [
        "Write a Python implementation of a segment tree supporting point updates and range sum queries in O(log n) time.",
        "Explain how photovoltaics convert sunlight into electrical current across a doped silicon p-n junction.",
    ]
    tr_chats = base_tr + [tok.encode(f"<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n").ids for q in extra_train_topics]
    val_chats = base_val + [tok.encode(f"<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n").ids for q in extra_val_topics]
    return chunks, tr_chats, val_chats


def per_slot_s8_ste(ctx_5l: torch.Tensor) -> torch.Tensor:
    """Exact phone-matched per-slot (5 x 2048) S8 quantization matching Prefill-hidden IngestContext!"""
    s = ctx_5l.view(ctx_5l.shape[0], 5, 2048)
    sc = (s.abs().amax(dim=-1, keepdim=True) / 127.0).clamp_min(1e-8)
    sq = torch.round(s / sc).clamp(-127, 127) * sc
    return ctx_5l + (sq.view_as(ctx_5l) - ctx_5l).detach()


class JointTrainableDFlash2(nn.Module):
    def __init__(self, st_orig: dict):
        super().__init__()
        self.p = nn.ParameterDict()
        for k, v in st_orig.items():
            # Freeze ONLY the 248K x 256 codebooks; train fc, hidden_norm, 5 layers, norm, AND sel_proj!
            if "codebook" in k:
                continue
            self.p[k.replace(".", "__")] = nn.Parameter(v.float().clone())

    def w(self, k: str, qat: bool = True) -> torch.Tensor:
        t = self.p[k.replace(".", "__")]
        if qat and t.ndim == 2 and t.shape[1] % 128 == 0:
            return base.w4_ste(t)
        return t

    def lin(self, x: torch.Tensor, k: str, qat: bool = True) -> torch.Tensor:
        return F.linear(base.s8_ste(x) if qat else x, self.w(k, qat))

    def forward_blocks(self, ctx_all: torch.Tensor, anchors: torch.Tensor, anchor_pos: torch.Tensor,
                       embed_w: torch.Tensor, B: int = 8, qat: bool = True):
        dev = ctx_all.device
        T = ctx_all.shape[0]
        M = anchors.shape[0]
        ctx_in = per_slot_s8_ste(ctx_all) if qat else ctx_all
        ctx_h = base.rms_norm_std_cuda(F.linear(ctx_in, self.w("fc.weight", qat)), self.w("hidden_norm.weight", False))
        ctx_pos = torch.arange(T, dtype=torch.long, device=dev)

        q_ids = torch.full((M, B), 248077, dtype=torch.long, device=dev)
        q_ids[:, 0] = anchors
        h = embed_w[q_ids.reshape(-1)].clone()
        q_pos = (anchor_pos.unsqueeze(1) + torch.arange(B, device=dev).unsqueeze(0)).reshape(-1)

        blk_id = torch.arange(M, device=dev).unsqueeze(1).expand(M, B).reshape(-1)
        b_off = torch.arange(B, device=dev).unsqueeze(0).expand(M, B).reshape(-1)
        ctx_mask = ctx_pos.unsqueeze(0) < anchor_pos[blk_id].unsqueeze(1)
        q_mask = (blk_id.unsqueeze(1) == blk_id.unsqueeze(0)) & (b_off.unsqueeze(1) >= b_off.unsqueeze(0))
        attn_bias = torch.zeros((M * B, T + M * B), dtype=torch.float32, device=dev).masked_fill(
            ~torch.cat([ctx_mask, q_mask], dim=1), -1e9
        )

        for l in range(5):
            px = f"layers.{l}."
            ck = base.rms_norm_std_cuda(self.lin(ctx_h, px + "self_attn.k_proj.weight", qat).reshape(T, 2, 128),
                                        self.w(px + "self_attn.k_norm.weight", False))
            cv = self.lin(ctx_h, px + "self_attn.v_proj.weight", qat).reshape(T, 2, 128)
            _, ck = base.apply_rope_full(ck, ck, ctx_pos)

            res = h
            hn = base.rms_norm_std_cuda(h, self.w(px + "input_layernorm.weight", False))
            ac = self.lin(hn, px + "attention_conv.kernel_projection.weight", qat).reshape(M * B, 2, 2, 128)
            hn = base.grouped_conv_1d_blocks(hn, ac[:, 0], self.w(px + "attention_conv.base_kernel", False)[0], B)
            qq = base.rms_norm_std_cuda(self.lin(hn, px + "self_attn.q_proj.weight", qat).reshape(M * B, 16, 128),
                                        self.w(px + "self_attn.q_norm.weight", False))
            qk = base.rms_norm_std_cuda(self.lin(hn, px + "self_attn.k_proj.weight", qat).reshape(M * B, 2, 128),
                                        self.w(px + "self_attn.k_norm.weight", False))
            qv = self.lin(hn, px + "self_attn.v_proj.weight", qat).reshape(M * B, 2, 128)
            qq, qk = base.apply_rope_full(qq, qk, q_pos)

            k_all = torch.cat([ck, qk], dim=0).transpose(0, 1).repeat_interleave(8, dim=0)
            v_all = torch.cat([cv, qv], dim=0).transpose(0, 1).repeat_interleave(8, dim=0)
            sc = torch.matmul(qq.transpose(0, 1), k_all.transpose(-1, -2)) * (128.0 ** -0.5) + attn_bias.unsqueeze(0)
            ao = torch.matmul(F.softmax(sc, dim=-1), v_all).transpose(0, 1).reshape(M * B, 2048)
            ao = self.lin(ao, px + "self_attn.o_proj.weight", qat)
            ao = base.grouped_conv_1d_blocks(ao, ac[:, 1], self.w(px + "attention_conv.base_kernel", False)[1], B)
            h = res + ao

            res = h
            hn = base.rms_norm_std_cuda(h, self.w(px + "post_attention_layernorm.weight", False))
            mc = self.lin(hn, px + "mlp_conv.kernel_projection.weight", qat).reshape(M * B, 2, 2, 128)
            hn = base.grouped_conv_1d_blocks(hn, mc[:, 0], self.w(px + "mlp_conv.base_kernel", False)[0], B)
            mo = self.lin(F.silu(self.lin(hn, px + "mlp.gate_proj.weight", qat)) *
                          self.lin(hn, px + "mlp.up_proj.weight", qat),
                          px + "mlp.down_proj.weight", qat)
            mo = base.grouped_conv_1d_blocks(mo, mc[:, 1], self.w(px + "mlp_conv.base_kernel", False)[1], B)
            h = res + mo

        h = base.rms_norm_std_cuda(h, self.w("norm.weight", False))
        h_pred = h.reshape(M, B, 2048)[:, 1:, :]  # [M, B-1, 2048]
        sel_h = self.lin(h_pred.reshape(-1, 2048), "candidate_selector.hidden_projection.weight", qat).reshape(M, B - 1, 256)
        return h_pred, sel_h

    def export_state_dict(self, st_orig: dict) -> dict:
        out = {k: v.clone() for k, v in st_orig.items()}
        for k, v in self.p.items():
            orig_k = k.replace("__", ".")
            out[orig_k] = v.detach().cpu().to(st_orig[orig_k].dtype)
        return out


@torch.no_grad()
def eval_local_greedy(st_dict, embed_w, lm_head_w, eval_seqs, block_sizes=(4, 6, 8), device="cuda:2"):
    """Exact phone-matched W4-G128 + per-slot S8 + Kq8 + CBs8 + Official LOCAL GREEDY evaluation!"""
    st = {}
    for k, v in st_dict.items():
        vf = v.float().to(device)
        if v.ndim == 2 and v.shape[1] % 128 == 0 and "codebook" not in k:
            vf = base.w4_ste(vf)
        elif "codebook" in k:
            vf = base.s8_ste(vf)
        st[k] = vf
    lm_w = lm_head_w.float().to(device)
    emb_w = embed_w.float().to(device)
    pred_cb = st["candidate_selector.predecessor_codebook"]
    succ_cb = st["candidate_selector.successor_codebook"]

    def lin(x, k): return F.linear(base.s8_ste(x), st[k])

    summary = {}
    for B in block_sizes:
        per_seq = {}
        for name, ctx_all_np, gen_ids, prompt_len in eval_seqs:
            ctx_all = torch.from_numpy(ctx_all_np).float().to(device)
            ctx_h = base.rms_norm_std_cuda(F.linear(per_slot_s8_ste(ctx_all), st["fc.weight"]), st["hidden_norm.weight"])
            T = ctx_h.shape[0]
            all_pos = torch.arange(T, dtype=torch.long, device=device)
            all_ck, all_cv = [], []
            for l in range(5):
                px = f"layers.{l}."
                ck = base.rms_norm_std_cuda(lin(ctx_h, px + "self_attn.k_proj.weight").reshape(T, 2, 128),
                                            st[px + "self_attn.k_norm.weight"])
                cv = lin(ctx_h, px + "self_attn.v_proj.weight").reshape(T, 2, 128)
                _, ck = base.apply_rope_full(ck, ck, all_pos)
                all_ck.append(base.s8_ste(ck))
                all_cv.append(cv.to(torch.float16).float())

            pos_in_gen, steps, tot_emitted = 0, 0, 0
            while pos_in_gen < len(gen_ids) - 1:
                ctx_len = prompt_len + pos_in_gen
                anchor = gen_ids[pos_in_gen]
                q_ids = [anchor] + [248077] * (B - 1)
                h = emb_w[q_ids].clone()
                q_pos = torch.arange(ctx_len, ctx_len + B, dtype=torch.long, device=device)
                for l in range(5):
                    px = f"layers.{l}."
                    ck, cv = all_ck[l][:ctx_len], all_cv[l][:ctx_len]
                    res = h
                    hn = base.rms_norm_std_cuda(h, st[px + "input_layernorm.weight"])
                    ac = lin(hn, px + "attention_conv.kernel_projection.weight").reshape(B, 2, 2, 128)
                    hn = base.grouped_conv_1d_blocks(hn, ac[:, 0], st[px + "attention_conv.base_kernel"][0], B)
                    qq = base.rms_norm_std_cuda(lin(hn, px + "self_attn.q_proj.weight").reshape(B, 16, 128), st[px + "self_attn.q_norm.weight"])
                    qk = base.rms_norm_std_cuda(lin(hn, px + "self_attn.k_proj.weight").reshape(B, 2, 128), st[px + "self_attn.k_norm.weight"])
                    qv = lin(hn, px + "self_attn.v_proj.weight").reshape(B, 2, 128)
                    qq, qk = base.apply_rope_full(qq, qk, q_pos)
                    k_all = torch.cat([ck, qk], dim=0).transpose(0, 1).repeat_interleave(8, dim=0)
                    v_all = torch.cat([cv, qv], dim=0).transpose(0, 1).repeat_interleave(8, dim=0)
                    scores = torch.matmul(qq.transpose(0, 1), k_all.transpose(-1, -2)) * (128.0 ** -0.5)
                    q_p = torch.arange(ctx_len, ctx_len + B, device=device).unsqueeze(1)
                    k_p = torch.arange(ctx_len + B, device=device).unsqueeze(0)
                    scores = scores.masked_fill(k_p > q_p, float("-inf"))
                    ao = torch.matmul(F.softmax(scores, dim=-1), v_all).transpose(0, 1).reshape(B, 2048)
                    ao = lin(ao, px + "self_attn.o_proj.weight")
                    ao = base.grouped_conv_1d_blocks(ao, ac[:, 1], st[px + "attention_conv.base_kernel"][1], B)
                    h = res + ao
                    res = h
                    hn = base.rms_norm_std_cuda(h, st[px + "post_attention_layernorm.weight"])
                    mc = lin(hn, px + "mlp_conv.kernel_projection.weight").reshape(B, 2, 2, 128)
                    hn = base.grouped_conv_1d_blocks(hn, mc[:, 0], st[px + "mlp_conv.base_kernel"][0], B)
                    mo = lin(F.silu(lin(hn, px + "mlp.gate_proj.weight")) * lin(hn, px + "mlp.up_proj.weight"),
                             px + "mlp.down_proj.weight")
                    mo = base.grouped_conv_1d_blocks(mo, mc[:, 1], st[px + "mlp_conv.base_kernel"][1], B)
                    h = res + mo
                h = base.rms_norm_std_cuda(h, st["norm.weight"])
                logits = F.linear(base.s8_ste(h[1:]), lm_w)
                top_vals, top_ids = torch.topk(logits, 16, dim=-1)
                sel_h = lin(h[1:], "candidate_selector.hidden_projection.weight")
                # Official DFlash2 Local Greedy forward path walk!
                prev_tok = anchor
                draft = []
                for step in range(B - 1):
                    pv = pred_cb[prev_tok] * sel_h[step]
                    sv = succ_cb[top_ids[step]]
                    sc = top_vals[step] + sv @ pv
                    bj = int(sc.argmax().item())
                    prev_tok = int(top_ids[step, bj].item())
                    draft.append(prev_tok)
                acc = 1
                for j in range(B - 1):
                    if pos_in_gen + 1 + j < len(gen_ids) and draft[j] == gen_ids[pos_in_gen + 1 + j]:
                        acc += 1
                    else:
                        break
                tot_emitted += min(acc, len(gen_ids) - 1 - pos_in_gen)
                pos_in_gen += acc
                steps += 1
            per_seq[name] = tot_emitted / max(steps, 1)
        summary[B] = per_seq
    return summary


def main():
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    tok = Tokenizer.from_file(str(MODEL_DIR / "tokenizer-compat/tokenizer.json"))
    model = base.Qwen4S4MultiGPU(MODEL_DIR, n_gpus=8)

    t0 = time.time()
    chunks, train_chats, val_chats = gather_general_data_v2(tok, chunk_len=512)
    print(f"[Collect v2] {len(chunks)} general chunks + {len(train_chats)} train chats (x112 tok) + {len(val_chats)} unseen val chats...", flush=True)

    # Helper to capture top-64 exact 4-bit teacher logits (indices + fp16 probs) alongside ctx_5l!
    def forward_with_top64(ids, need_all=False):
        cap, nt = model.forward_capture(ids, record_pred=False, record_ctx=True, need_all_tgts=need_all, need_last_tok=not need_all)
        return cap, nt

    # Actually capture teacher top-32 log-probs directly by overriding last_h -> top-32 in forward_capture!
    # We'll collect exact on-policy trajectories + final hidden states (just [T, 2048] fp16 -> tiny 4 KB/tok!)
    # so we can compute exact top-64 soft teacher targets on GPU during training without storing 248K logits!
    @torch.no_grad()
    def run_seq_with_final_h(ids):
        S = len(ids)
        pos_ids = torch.arange(model.seq_pos, model.seq_pos + S, dtype=torch.long, device="cuda:0")
        model.seq_pos += S
        h = model.embed_w[torch.tensor(ids, dtype=torch.long, device="cuda:0")].repeat(1, 4)
        tap_set = {20, 24, 28, 32, 36}
        ctx_taps = []
        for l in range(model.num_layers):
            if l == 1:
                h = (h.float() + model._run_ple(h, ids).float()).to(torch.float16)
            d = model.layers[l]
            dev = d["dev"]
            if h.device != torch.device(dev):
                h = h.to(dev)
            x_in, inj = base.gated_residual_cuda(h, *d["attn_hc"])
            if l in tap_set:
                ctx_taps.append(x_in.cpu().numpy())
            blk = model._run_linear_attn(l, x_in) if model.layer_types[l] == "linear_attention" else model._run_full_attn(l, x_in, pos_ids)
            h = (h.float() + (blk.float().unsqueeze(-2) * inj.float().unsqueeze(-1)).reshape(S, 8192)).to(torch.float16)
            x_in, inj = base.gated_residual_cuda(h, *d["mlp_hc"])
            blk, _ = model._run_moe(l, x_in)
            h = (h.float() + (blk.float().unsqueeze(-2) * inj.float().unsqueeze(-1)).reshape(S, 8192)).to(torch.float16)
        ctx_5l = np.concatenate(ctx_taps, axis=-1)
        last_h = base.gated_residual_cuda(h, *model.final_hc)
        tgts = []
        for a in range(0, S, 64):
            lg = F.linear(last_h[a:a + 64].float(), model.lm_head_w.float())
            tgts.append(lg.argmax(dim=-1).cpu().numpy().astype(np.int32))
        tgt_ids = np.concatenate(tgts, axis=0)
        return ctx_5l, last_h.to(torch.float16).cpu().numpy(), tgt_ids

    df_train_seqs = []
    for ci, (lbl, ids) in enumerate(chunks):
        model.reset()
        ctx_5l, last_h, tgt_ids = run_seq_with_final_h(ids)
        df_train_seqs.append((ctx_5l, last_h, np.array(ids, dtype=np.int32), tgt_ids, False, 1))
        if (ci + 1) % 20 == 0 or ci + 1 == len(chunks):
            print(f"  prefill chunk {ci+1}/{len(chunks)} ({time.time()-t0:.1f}s)", flush=True)

    for pi, pids in enumerate(train_chats):
        model.reset()
        ctx0, lh0, tg0 = run_seq_with_final_h(pids)
        nt = int(tg0[-1])
        ctxs, lhs = [ctx0], [lh0]
        seq_ids = list(pids) + [nt]
        for _ in range(111):
            c1, l1, t1 = run_seq_with_final_h([nt])
            nt = int(t1[-1])
            ctxs.append(c1); lhs.append(l1); seq_ids.append(nt)
        df_train_seqs.append((
            np.concatenate(ctxs, axis=0),
            np.concatenate(lhs, axis=0),
            np.array(seq_ids[:-1], dtype=np.int32),
            np.array(seq_ids[1:], dtype=np.int32),
            True, len(pids),
        ))
        if (pi + 1) % 10 == 0 or pi + 1 == len(train_chats):
            print(f"  train chat {pi+1}/{len(train_chats)} ({time.time()-t0:.1f}s)", flush=True)

    # Evaluate on the six held-out validation chats.
    df_eval_seqs = []
    for vi, pids in enumerate(val_chats):
        model.reset()
        c0, _, t0_ = run_seq_with_final_h(pids)
        nt = int(t0_[-1])
        ctxs, gen_ids = [c0], [nt]
        for _ in range(63):
            c1, _, t1 = run_seq_with_final_h([nt])
            nt = int(t1[-1])
            ctxs.append(c1); gen_ids.append(nt)
        df_eval_seqs.append((f"val_chat{vi}", np.concatenate(ctxs, axis=0), gen_ids, len(pids)))
    print(f"[Collect v2] All traces collected in {time.time()-t0:.1f}s!", flush=True)

    embed_w_cpu = model.embed_w.float().cpu()
    lm_head_w_cpu = model.lm_head_w.float().cpu()
    del model
    torch.cuda.empty_cache()

    # Load stock DFlash2 + evaluate Stock & QAT-v1 baseline with EXACT Local Greedy!
    st_orig = load_file(str(DFLASH_DIR / "model.safetensors"))
    base_res = eval_local_greedy(st_orig, embed_w_cpu, lm_head_w_cpu, df_eval_seqs, block_sizes=(4, 6, 8), device="cuda:2")
    val_b6_stock = float(np.mean(list(base_res[6].values())))
    print("[Stock Local-Greedy]", base.validation_summary(base_res), flush=True)

    v1_path = Path(os.environ.get("QWEN4_QAT_V1_CKPT", "./work/dflash2_qat_v1/dflash2_qat_best.safetensors"))
    if v1_path.exists():
        st_v1 = load_file(str(v1_path))
        v1_res = eval_local_greedy(st_v1, embed_w_cpu, lm_head_w_cpu, df_eval_seqs, block_sizes=(4, 6, 8), device="cuda:2")
        print("[QAT-v1 Local-Greedy]", base.validation_summary(v1_res), flush=True)

    # Train JointTrainableDFlash2 on cuda:0 + LM head & quantized codebooks on cuda:1!
    dev0, dev1 = "cuda:0", "cuda:1"
    df_mod = JointTrainableDFlash2(st_orig).to(dev0)
    emb_gpu = embed_w_cpu.to(dev0)
    lm_gpu = lm_head_w_cpu.to(dev1)
    pred_cb_q = base.s8_ste(st_orig["candidate_selector.predecessor_codebook"].float().to(dev1))
    succ_cb_q = base.s8_ste(st_orig["candidate_selector.successor_codebook"].float().to(dev1))

    n_epochs = 10
    opt = torch.optim.AdamW(df_mod.parameters(), lr=6e-5, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_epochs, eta_min=5e-6)
    pos_wts = torch.tensor([1.00, 0.90, 0.80, 0.70, 0.55, 0.40, 0.30], device=dev1)

    best_val_b6 = val_b6_stock
    best_sd = None
    rng = random.Random(202612)

    for ep in range(1, n_epochs + 1):
        t_ep = time.time()
        df_mod.train()
        order = list(range(len(df_train_seqs)))
        rng.shuffle(order)
        tot_loss, n_steps = 0.0, 0
        opt.zero_grad(set_to_none=True)
        accum_n = 0

        for idx_s in order:
            ctx_np, lh_np, ids_np, tgts_np, is_dec, p_len = df_train_seqs[idx_s]
            T = ctx_np.shape[0]
            B = 8
            if T < p_len + B + 2:
                continue
            cand_pos = list(range(p_len, T - B, 3)) if is_dec else list(range(8, T - B, 14))
            if not cand_pos:
                continue
            if len(cand_pos) > 24:
                cand_pos = sorted(rng.sample(cand_pos, 24))
            M = len(cand_pos)
            ctx_t = torch.from_numpy(ctx_np).float().to(dev0)
            ap_t = torch.tensor(cand_pos, dtype=torch.long, device=dev0)
            anc_t = torch.from_numpy(ids_np[cand_pos]).long().to(dev0)

            tgt_mat = np.zeros((M, B - 1), dtype=np.int64)
            prev_mat = np.zeros((M, B - 1), dtype=np.int64)
            lh_idx = np.zeros((M, B - 1), dtype=np.int64)
            msk_mat = np.zeros((M, B - 1), dtype=np.float32)
            for mi, p in enumerate(cand_pos):
                on_pol = True
                for k in range(B - 1):
                    tgt_mat[mi, k] = int(tgts_np[p + k])
                    prev_mat[mi, k] = int(ids_np[p]) if k == 0 else int(tgts_np[p + k - 1])
                    lh_idx[mi, k] = p + k
                    if on_pol:
                        msk_mat[mi, k] = 1.0
                    if not is_dec and int(ids_np[p + k + 1]) != int(tgts_np[p + k]):
                        on_pol = False

            h_pred, sel_h = df_mod.forward_blocks(ctx_t, anc_t, ap_t, emb_gpu, B=B, qat=True)
            h_p1 = base.s8_ste(h_pred).to(dev1)
            sel_h1 = sel_h.to(dev1)
            logits = F.linear(h_p1.reshape(-1, 2048), lm_gpu)  # [M*(B-1), V]

            tgt_flat = torch.from_numpy(tgt_mat.reshape(-1)).to(dev1)
            prev_flat = torch.from_numpy(prev_mat.reshape(-1)).to(dev1)
            msk_flat = (torch.from_numpy(msk_mat).to(dev1) * pos_wts[:B - 1].unsqueeze(0)).reshape(-1)
            denom = msk_flat.sum().clamp_min(1.0)

            # 1. Exact 1-hot unary CE loss
            loss_ce = (F.cross_entropy(logits, tgt_flat, reduction="none") * msk_flat).sum() / denom

            # 2. Top-64 exact 4-bit Qwen4 teacher soft KL distillation!
            with torch.no_grad():
                t_lh = torch.from_numpy(lh_np[lh_idx.reshape(-1)]).float().to(dev1)
                t_logits = F.linear(t_lh, lm_gpu)
                t_top_v, t_top_i = torch.topk(t_logits, 64, dim=-1)
                t_probs = F.softmax(t_top_v, dim=-1)
            s_top_v = logits.gather(1, t_top_i)
            s_logp = F.log_softmax(s_top_v, dim=-1)
            kl_per = -(t_probs * (s_logp - t_probs.clamp_min(1e-9).log())).sum(dim=-1)
            loss_kl = (kl_per * msk_flat).sum() / denom

            # 3. Exact Local-Greedy CandidateSelector pair-conditioned CE loss over Top-32 + tgt!
            with torch.no_grad():
                cand_ids = torch.topk(logits, 31, dim=-1).indices  # [N, 31]
                # Ensure ground-truth target is always column 0 so label = 0 when training selector!
                # Mask out duplicate tgt in cols 1..31 if present
                dup = (cand_ids == tgt_flat.unsqueeze(1))
                all_cands = torch.cat([tgt_flat.unsqueeze(1), cand_ids], dim=1)  # [N, 32]
            c_unary = logits.gather(1, all_cands)  # [N, 32]
            pv = pred_cb_q[prev_flat] * sel_h1.reshape(-1, 256)  # [N, 256]
            sv = succ_cb_q[all_cands]  # [N, 32, 256]
            c_scores = c_unary + torch.einsum("ncd,nd->nc", sv, pv)
            # Suppress exact duplicate of col 0 in cols 1..31 so softmax doesn't split target mass!
            c_scores[:, 1:] = c_scores[:, 1:].masked_fill(dup, -1e9)
            sel_ce = F.cross_entropy(c_scores, torch.zeros(c_scores.shape[0], dtype=torch.long, device=dev1), reduction="none")
            loss_sel = (sel_ce * msk_flat).sum() / denom

            loss = (0.45 * loss_ce + 0.45 * loss_kl + 0.35 * loss_sel) / 2.0
            loss.backward()
            accum_n += 1
            tot_loss += float(loss.item() * 2.0)
            n_steps += 1
            if accum_n >= 2:
                torch.nn.utils.clip_grad_norm_(df_mod.parameters(), 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
                accum_n = 0
        if accum_n > 0:
            torch.nn.utils.clip_grad_norm_(df_mod.parameters(), 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
        sched.step()

        cur_sd = df_mod.export_state_dict(st_orig)
        ev = eval_local_greedy(cur_sd, embed_w_cpu, lm_head_w_cpu, df_eval_seqs, block_sizes=(4, 6, 8), device="cuda:2")
        val_b6 = float(np.mean(list(ev[6].values())))
        print(f"[Ep {ep:2d}/{n_epochs}] loss={tot_loss/max(n_steps,1):.4f} lr={sched.get_last_lr()[0]:.1e} ({time.time()-t_ep:.1f}s) | "
              f"{base.validation_summary(ev)}", flush=True)
        if val_b6 > best_val_b6:
            best_val_b6 = val_b6
            best_sd = cur_sd
            save_file(best_sd, str(WORK_DIR / "dflash2_qat_v2_best.safetensors"))

    if best_sd is not None:
        out_bin = OUT_DIR / "q4-dflash2-qat-v2-w4-i8mm.bin"
        export_df24(best_sd, out_bin)
        print(f"[DONE] Best unseen val6 B=6 avg_AL={best_val_b6:.3f} (vs stock {val_b6_stock:.3f}) -> {out_bin}", flush=True)
    else:
        print("[DONE] Stock remained best on unseen val6.", flush=True)


if __name__ == "__main__":
    main()
