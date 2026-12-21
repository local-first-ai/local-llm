#!/usr/bin/env python3
"""Quantization & Bug Audit for DFlash2 on V100 GPU:
Compares exact BF16 vs W4-G128 weights vs S8 activations vs S8 LM head vs INT8 K-cache
on a supplied reference trajectory.
"""
import argparse
import os
import json, sys, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from tokenizers import Tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "export"))
import qwen4_ref as qr

DFLASH_DIR = Path(os.environ.get("QWEN4_DFLASH_DIR", "./Qwen4-35B-A3B-Dflash2"))
MODEL_DIR = Path(os.environ.get("QWEN4_MODEL_DIR", "./Qwen4-35B-A3B"))


def rms_norm_std(x, w, eps=1e-6):
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)) * w.float()


def apply_rope_full(q, k, pos, theta=1e7):
    dim = q.shape[-1]
    inv = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float32, device=q.device) / dim))
    freqs = pos.float().unsqueeze(-1) * inv.unsqueeze(0)
    cos = torch.cat([freqs.cos(), freqs.cos()], dim=-1).unsqueeze(1)
    sin = torch.cat([freqs.sin(), freqs.sin()], dim=-1).unsqueeze(1)
    def rot(x):
        x1, x2 = x[..., :dim // 2], x[..., dim // 2:]
        return x * cos + torch.cat([-x2, x1], dim=-1) * sin
    return rot(q), rot(k)


def grouped_conv_1d(x, delta, base, block_size=8):
    S = x.shape[0]
    blocks = x.reshape(S, 128, 16)
    coeffs = base.reshape(1, 2, 128, 16) + delta.unsqueeze(-1)
    out = coeffs[:, 0] * blocks
    pos = torch.arange(S, device=x.device) % block_size
    shifted = F.pad(blocks[:-1], (0, 0, 0, 0, 1, 0))
    out = out + coeffs[:, 1] * shifted * (pos >= 1).view(-1, 1, 1)
    return out.reshape(S, 2048)


def q_s8_row(x):
    sc = (x.abs().amax(dim=-1, keepdim=True) / 127.0).clamp_min(1e-8)
    return torch.round(x / sc).clamp(-127, 127) * sc


def q_w4_g128(w):
    wf = w.float().view(w.shape[0], w.shape[1] // 128, 128)
    sc = (wf.abs().amax(dim=-1, keepdim=True) / 7.0).clamp_min(1e-8).to(torch.float16).float()
    return (torch.round(wf / sc).clamp(-8, 7) * sc).view_as(w)


def q_w8_row(w):
    wf = w.float()
    sc = (wf.abs().amax(dim=-1, keepdim=True) / 127.0).clamp_min(1e-8).to(torch.float16).float()
    return torch.round(wf / sc).clamp(-127, 127) * sc


@torch.no_grad()
def eval_dflash(st_orig, embed_w, lm_head_w, ctx_all, gen_ids, prompt_len,
                w_mode="bf16", act_s8=False, lm_s8=False, k_q8=False, cb_s8=False,
                block_size=8, tau=0.0, min_b=2):
    dev = "cuda:0"
    st = {}
    for k, v in st_orig.items():
        vf = v.float().to(dev)
        if v.ndim == 2 and v.shape[1] % 128 == 0 and "codebook" not in k:
            if w_mode == "w4":
                vf = q_w4_g128(vf)
            elif w_mode == "w4_fc8":
                vf = q_w8_row(vf) if ("fc." in k or "hidden_projection" in k) else q_w4_g128(vf)
            elif w_mode == "w8":
                vf = q_w8_row(vf)
        elif "codebook" in k and cb_s8:
            vf = q_w8_row(vf)
        st[k] = vf

    def lin(x, w):
        return F.linear(q_s8_row(x) if act_s8 else x, w)

    lm_w = q_w4_g128(lm_head_w.float().to(dev)) if w_mode != "bf16" else lm_head_w.float().to(dev)
    emb_w = embed_w.float().to(dev)

    ctx_h = rms_norm_std(lin(ctx_all.to(dev), st["fc.weight"]), st["hidden_norm.weight"])
    T = ctx_h.shape[0]
    all_pos = torch.arange(T, dtype=torch.long, device=dev)
    all_ck, all_cv = [], []
    for l in range(5):
        p = f"layers.{l}."
        ck = rms_norm_std(lin(ctx_h, st[p + "self_attn.k_proj.weight"]).reshape(T, 2, 128),
                          st[p + "self_attn.k_norm.weight"])
        cv = lin(ctx_h, st[p + "self_attn.v_proj.weight"]).reshape(T, 2, 128)
        _, ck = apply_rope_full(ck, ck, all_pos)
        if k_q8:
            ck = q_s8_row(ck)
            cv = cv.to(torch.float16).float()
        all_ck.append(ck)
        all_cv.append(cv)

    pos_in_gen = 0
    steps = 0
    total_emitted = 0
    eff_b_sum = 0
    B = block_size
    while pos_in_gen < len(gen_ids) - 1:
        ctx_len = prompt_len + pos_in_gen
        anchor = gen_ids[pos_in_gen]
        q_ids = [anchor] + [248077] * (B - 1)
        h = emb_w[q_ids].clone()
        q_pos = torch.arange(ctx_len, ctx_len + B, dtype=torch.long, device=dev)
        for l in range(5):
            p = f"layers.{l}."
            ck, cv = all_ck[l][:ctx_len], all_cv[l][:ctx_len]
            res = h
            hn = rms_norm_std(h, st[p + "input_layernorm.weight"])
            ac = lin(hn, st[p + "attention_conv.kernel_projection.weight"]).reshape(B, 2, 2, 128)
            hn = grouped_conv_1d(hn, ac[:, 0], st[p + "attention_conv.base_kernel"][0], B)
            qq = rms_norm_std(lin(hn, st[p + "self_attn.q_proj.weight"]).reshape(B, 16, 128), st[p + "self_attn.q_norm.weight"])
            qk = rms_norm_std(lin(hn, st[p + "self_attn.k_proj.weight"]).reshape(B, 2, 128), st[p + "self_attn.k_norm.weight"])
            qv = lin(hn, st[p + "self_attn.v_proj.weight"]).reshape(B, 2, 128)
            qq, qk = apply_rope_full(qq, qk, q_pos)
            k_all = torch.cat([ck, qk], dim=0).transpose(0, 1).repeat_interleave(8, dim=0)
            v_all = torch.cat([cv, qv], dim=0).transpose(0, 1).repeat_interleave(8, dim=0)
            scores = torch.matmul(qq.transpose(0, 1), k_all.transpose(-1, -2)) * (128.0 ** -0.5)
            q_p = torch.arange(ctx_len, ctx_len + B, device=dev).unsqueeze(1)
            k_p = torch.arange(ctx_len + B, device=dev).unsqueeze(0)
            scores = scores.masked_fill(k_p > q_p, float("-inf"))
            attn_out = torch.matmul(F.softmax(scores, dim=-1), v_all).transpose(0, 1).reshape(B, 2048)
            attn_out = lin(attn_out, st[p + "self_attn.o_proj.weight"])
            attn_out = grouped_conv_1d(attn_out, ac[:, 1], st[p + "attention_conv.base_kernel"][1], B)
            h = res + attn_out
            res = h
            hn = rms_norm_std(h, st[p + "post_attention_layernorm.weight"])
            mc = lin(hn, st[p + "mlp_conv.kernel_projection.weight"]).reshape(B, 2, 2, 128)
            hn = grouped_conv_1d(hn, mc[:, 0], st[p + "mlp_conv.base_kernel"][0], B)
            mlp_out = lin(F.silu(lin(hn, st[p + "mlp.gate_proj.weight"])) * lin(hn, st[p + "mlp.up_proj.weight"]),
                          st[p + "mlp.down_proj.weight"])
            mlp_out = grouped_conv_1d(mlp_out, mc[:, 1], st[p + "mlp_conv.base_kernel"][1], B)
            h = res + mlp_out

        h = rms_norm_std(h, st["norm.weight"])
        h_pred = q_s8_row(h[1:]) if lm_s8 else h[1:]
        logits = F.linear(h_pred, lm_w)
        top_vals, top_ids = torch.topk(logits, 16, dim=-1)
        sel_h = lin(h[1:], st["candidate_selector.hidden_projection.weight"])
        pred_cb = st["candidate_selector.predecessor_codebook"]
        succ_cb = st["candidate_selector.successor_codebook"]
        dp = torch.zeros(16, device=dev)
        back = []
        for step in range(B - 1):
            succ = succ_cb[top_ids[step]]
            if step == 0:
                pred = pred_cb[anchor].unsqueeze(0)
                dp = top_vals[0] + ((pred * sel_h[0].unsqueeze(0)) @ succ.T).squeeze(0)
                back.append(torch.zeros(16, dtype=torch.long, device=dev))
            else:
                pred = pred_cb[top_ids[step - 1]]
                edge = (pred * sel_h[step].unsqueeze(0)) @ succ.T
                dp, bp = (dp.unsqueeze(1) + top_vals[step].unsqueeze(0) + edge).max(dim=0)
                back.append(bp)
        idx = int(dp.argmax().item())
        draft = [0] * (B - 1)
        for step in range(B - 2, -1, -1):
            draft[step] = int(top_ids[step, idx].item())
            idx = int(back[step][idx].item())

        b_eff = B
        if tau > 0.0:
            for s in range(B - 1):
                if (top_vals[s, 0] - top_vals[s, 1]).item() < tau and (s + 2) >= min_b:
                    b_eff = min(B, s + 2)
                    break
        eff_b_sum += b_eff
        acc = 1
        for k in range(b_eff - 1):
            if pos_in_gen + 1 + k < len(gen_ids) and draft[k] == gen_ids[pos_in_gen + 1 + k]:
                acc += 1
            else:
                break
        pos_in_gen += acc
        total_emitted += acc
        steps += 1
    return total_emitted / max(steps, 1), eff_b_sum / max(steps, 1), steps


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("trace", type=Path, help="Reference .npz generated by qwen4_ref.py")
    args = parser.parse_args()
    with np.load(args.trace, allow_pickle=False) as trace:
        prompt_ids = trace["prompt_ids"].tolist()
        s4_gen = trace["gen_ids"].tolist()
    if not prompt_ids or len(s4_gen) < 2:
        parser.error("Provide a nonempty prompt and at least two generated token IDs")
    torch.set_num_threads(40)
    store = qr.SafetensorsStore(MODEL_DIR)
    runner = qr.Qwen4ReferenceRunner(store, quant_mode="bf16")
    # Replay the supplied generation using the matching prompt.
    t0 = time.time()
    runner.reset_state()
    full_ids = prompt_ids + s4_gen[:-1]
    S = len(full_ids)
    pos_ids = torch.arange(S, dtype=torch.long)
    h = runner.embed_w[full_ids].float().repeat(1, 4)
    caps = {}
    for l in range(40):
        if l == 1:
            h = h + runner._run_ple(h, full_ids)
        d = runner.layers[l]
        x_in, inj = qr.gated_residual(h, *d["attn_hc"])
        if l in (20, 24, 28, 32, 36):
            caps[l] = x_in.clone()
        blk = runner._run_linear_attn(l, x_in) if runner.layer_types[l] == "linear_attention" else runner._run_full_attn(l, x_in, pos_ids)
        h = h + (blk.unsqueeze(-2) * inj.unsqueeze(-1)).reshape(S, 8192)
        x_in, inj = qr.gated_residual(h, *d["mlp_hc"])
        blk = runner._run_moe(l, x_in)
        h = h + (blk.unsqueeze(-2) * inj.unsqueeze(-1)).reshape(S, 8192)
    ctx_all = torch.cat([caps[l] for l in (20, 24, 28, 32, 36)], dim=-1)
    print(f"Captured {len(full_ids)}-token context in {time.time()-t0:.1f}s", flush=True)

    st_orig = load_file(str(DFLASH_DIR / "model.safetensors"))
    for label, kw in [
        ("BF16 full (B=8)",                          dict(w_mode="bf16")),
        ("W4 weights only (B=8)",                    dict(w_mode="w4")),
        ("W4 + S8 acts + S8 LM + Kq8 + CBs8 (OURS)", dict(w_mode="w4", act_s8=True, lm_s8=True, k_q8=True, cb_s8=True)),
        ("W4 + S8 acts + FP32 LM + Kq8 + CBs8",      dict(w_mode="w4", act_s8=True, lm_s8=False, k_q8=True, cb_s8=True)),
        ("W4_fc8 + S8 acts + S8 LM + Kq8 + CBs8",    dict(w_mode="w4_fc8", act_s8=True, lm_s8=True, k_q8=True, cb_s8=True)),
        ("W8 all + S8 acts + S8 LM + Kq8 + CBs8",    dict(w_mode="w8", act_s8=True, lm_s8=True, k_q8=True, cb_s8=True)),
        ("W4 OURS + tau=1.5 min_b=2",                dict(w_mode="w4", act_s8=True, lm_s8=True, k_q8=True, cb_s8=True, tau=1.5, min_b=2)),
        ("W8 all  + tau=1.5 min_b=2",                dict(w_mode="w8", act_s8=True, lm_s8=True, k_q8=True, cb_s8=True, tau=1.5, min_b=2)),
    ]:
        al, eb, stp = eval_dflash(st_orig, runner.embed_w, runner.lm_head_w, ctx_all, s4_gen, len(prompt_ids), **kw)
        print(f"  {label:44s} | avg_AL={al:.2f} eff_B={eb:.2f} (steps={stp:2d})", flush=True)


if __name__ == "__main__":
    main()
