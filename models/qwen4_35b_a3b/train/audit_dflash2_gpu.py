#!/usr/bin/env python3
"""Fast multi-GPU DFlash2 diagnostic on V100s:
Tests ALL candidate target_layer_ids tap definitions, 0-idx vs 1-idx, causal vs non-causal,
BF16 vs W4-G128 on a supplied prompt (32 steps).
"""
import argparse
import os
import json, math, sys, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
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


class DFlash2GPU:
    def __init__(self, ckpt_dir: Path, embed_w: torch.Tensor, lm_head_w: torch.Tensor, device="cuda:0"):
        self.device = device
        self.cfg = json.loads((ckpt_dir / "config.json").read_text())
        st = load_file(str(ckpt_dir / "model.safetensors"))
        self.st = {k: v.float().to(device) for k, v in st.items()}
        self.embed_w = embed_w.float().to(device)
        self.lm_head_w = lm_head_w.float().to(device)
        self.mask_id = self.cfg["dflash_config"]["mask_token_id"]
        self.block_size = self.cfg["block_size"]
        print(f"embed_w[{self.mask_id}] norm={self.embed_w[self.mask_id].norm().item():.4f}, "
              f"embed_w[248068] norm={self.embed_w[248068].norm().item():.4f}", flush=True)

    @torch.no_grad()
    def eval_sequence(self, ctx_all: torch.Tensor, gen_ids: list[int], prompt_len: int,
                      causal=True, use_viterbi=True, ctx_shift=0):
        """Evaluate average accepted length across len(gen_ids)-1 steps given full sequence context [prompt_len + len(gen_ids), 10240]."""
        st = self.st
        B = self.block_size
        dev = self.device
        # Precompute ALL context K/V for the entire trace once!
        ctx_h = rms_norm_std(F.linear(ctx_all.to(dev), st["fc.weight"]), st["hidden_norm.weight"])
        T = ctx_h.shape[0]
        all_pos = torch.arange(T, dtype=torch.long, device=dev)
        all_ck, all_cv = [], []
        for l in range(5):
            p = f"layers.{l}."
            ck = rms_norm_std(F.linear(ctx_h, st[p + "self_attn.k_proj.weight"]).reshape(T, 2, 128),
                              st[p + "self_attn.k_norm.weight"])
            cv = F.linear(ctx_h, st[p + "self_attn.v_proj.weight"]).reshape(T, 2, 128)
            _, ck = apply_rope_full(ck, ck, all_pos)
            all_ck.append(ck)
            all_cv.append(cv)

        # Simulate greedy speculative decoding over gen_ids[0..]
        pos_in_gen = 0
        steps = 0
        total_emitted = 0
        first_step_pred = None
        while pos_in_gen < len(gen_ids) - 1:
            ctx_len = prompt_len + pos_in_gen + ctx_shift
            anchor = gen_ids[pos_in_gen]
            q_ids = [anchor] + [self.mask_id] * (B - 1)
            h = self.embed_w[q_ids].clone()
            q_pos = torch.arange(ctx_len, ctx_len + B, dtype=torch.long, device=dev)
            for l in range(5):
                p = f"layers.{l}."
                ck = all_ck[l][:ctx_len]
                cv = all_cv[l][:ctx_len]
                res = h
                hn = rms_norm_std(h, st[p + "input_layernorm.weight"])
                ac = F.linear(hn, st[p + "attention_conv.kernel_projection.weight"]).reshape(B, 2, 2, 128)
                hn = grouped_conv_1d(hn, ac[:, 0], st[p + "attention_conv.base_kernel"][0], B)
                qq = rms_norm_std(F.linear(hn, st[p + "self_attn.q_proj.weight"]).reshape(B, 16, 128),
                                  st[p + "self_attn.q_norm.weight"])
                qk = rms_norm_std(F.linear(hn, st[p + "self_attn.k_proj.weight"]).reshape(B, 2, 128),
                                  st[p + "self_attn.k_norm.weight"])
                qv = F.linear(hn, st[p + "self_attn.v_proj.weight"]).reshape(B, 2, 128)
                qq, qk = apply_rope_full(qq, qk, q_pos)
                k_all = torch.cat([ck, qk], dim=0).transpose(0, 1).repeat_interleave(8, dim=0)
                v_all = torch.cat([cv, qv], dim=0).transpose(0, 1).repeat_interleave(8, dim=0)
                scores = torch.matmul(qq.transpose(0, 1), k_all.transpose(-1, -2)) * (128.0 ** -0.5)
                if causal:
                    q_p = torch.arange(ctx_len, ctx_len + B, device=dev).unsqueeze(1)
                    k_p = torch.arange(ctx_len + B, device=dev).unsqueeze(0)
                    scores = scores.masked_fill(k_p > q_p, float("-inf"))
                attn_out = torch.matmul(F.softmax(scores, dim=-1), v_all).transpose(0, 1).reshape(B, 2048)
                attn_out = F.linear(attn_out, st[p + "self_attn.o_proj.weight"])
                attn_out = grouped_conv_1d(attn_out, ac[:, 1], st[p + "attention_conv.base_kernel"][1], B)
                h = res + attn_out
                res = h
                hn = rms_norm_std(h, st[p + "post_attention_layernorm.weight"])
                mc = F.linear(hn, st[p + "mlp_conv.kernel_projection.weight"]).reshape(B, 2, 2, 128)
                hn = grouped_conv_1d(hn, mc[:, 0], st[p + "mlp_conv.base_kernel"][0], B)
                mlp_out = F.linear(
                    F.silu(F.linear(hn, st[p + "mlp.gate_proj.weight"])) * F.linear(hn, st[p + "mlp.up_proj.weight"]),
                    st[p + "mlp.down_proj.weight"],
                )
                mlp_out = grouped_conv_1d(mlp_out, mc[:, 1], st[p + "mlp_conv.base_kernel"][1], B)
                h = res + mlp_out

            h = rms_norm_std(h, st["norm.weight"])
            logits = F.linear(h[1:], self.lm_head_w)  # [7, V]
            if not use_viterbi:
                draft = logits.argmax(dim=-1).tolist()
            else:
                top_vals, top_ids = torch.topk(logits, 16, dim=-1)
                sel_h = F.linear(h[1:], st["candidate_selector.hidden_projection.weight"])
                pred_cb = st["candidate_selector.predecessor_codebook"]
                succ_cb = st["candidate_selector.successor_codebook"]
                dp = torch.zeros(16, device=dev)
                back = []
                for step in range(7):
                    succ = succ_cb[top_ids[step]]
                    if step == 0:
                        pred = pred_cb[anchor].unsqueeze(0)
                        edge = (pred * sel_h[0].unsqueeze(0)) @ succ.T
                        dp = top_vals[0] + edge.squeeze(0)
                        back.append(torch.zeros(16, dtype=torch.long, device=dev))
                    else:
                        pred = pred_cb[top_ids[step - 1]]
                        edge = (pred * sel_h[step].unsqueeze(0)) @ succ.T
                        scores_mat = dp.unsqueeze(1) + top_vals[step].unsqueeze(0) + edge
                        dp, bp = scores_mat.max(dim=0)
                        back.append(bp)
                idx = int(dp.argmax().item())
                draft = [0] * 7
                for step in range(6, -1, -1):
                    draft[step] = int(top_ids[step, idx].item())
                    idx = int(back[step][idx].item())
            if first_step_pred is None:
                first_step_pred = draft
            acc = 1
            for k in range(B - 1):
                if pos_in_gen + 1 + k < len(gen_ids) and draft[k] == gen_ids[pos_in_gen + 1 + k]:
                    acc += 1
                else:
                    break
            pos_in_gen += acc
            total_emitted += acc
            steps += 1
        return total_emitted / max(steps, 1), steps, first_step_pred


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("trace", type=Path, help="Reference .npz generated by qwen4_ref.py")
    args = parser.parse_args()
    with np.load(args.trace, allow_pickle=False) as trace:
        prompt_ids = trace["prompt_ids"].tolist()
    if not prompt_ids:
        parser.error("Provide a nonempty prompt")
    torch.set_num_threads(40)
    store = qr.SafetensorsStore(MODEL_DIR)
    runner = qr.Qwen4ReferenceRunner(store, quant_mode="bf16")
    tok = Tokenizer.from_file(str(MODEL_DIR / "tokenizer-compat/tokenizer.json"))

    t0 = time.time()
    runner.reset_state()
    # Run prefill + 31 decode steps while recording ALL candidate taps at layers 18..36!
    taps = {name: {l: [] for l in range(18, 37)} for name in [
        "attn_hc_in", "mlp_hc_in", "post_mean4", "post_sum4", "post_s0", "post_final_hc"
    ]}

    def forward_capture(ids):
        S = len(ids)
        pos_ids = torch.arange(runner.seq_pos, runner.seq_pos + S, dtype=torch.long)
        runner.seq_pos += S
        h = runner.embed_w[ids].float().repeat(1, 4)
        for l in range(40):
            if l == 1:
                h = h + runner._run_ple(h, ids)
            d = runner.layers[l]
            x_in, inj = qr.gated_residual(h, *d["attn_hc"])
            if 18 <= l <= 36:
                taps["attn_hc_in"][l].append(x_in.clone())
            blk = runner._run_linear_attn(l, x_in) if runner.layer_types[l] == "linear_attention" else runner._run_full_attn(l, x_in, pos_ids)
            h = h + (blk.unsqueeze(-2) * inj.unsqueeze(-1)).reshape(S, 8192)
            x_in, inj = qr.gated_residual(h, *d["mlp_hc"])
            if 18 <= l <= 36:
                taps["mlp_hc_in"][l].append(x_in.clone())
            blk = runner._run_moe(l, x_in)
            h = h + (blk.unsqueeze(-2) * inj.unsqueeze(-1)).reshape(S, 8192)
            if 18 <= l <= 36:
                taps["post_mean4"][l].append(h.reshape(S, 4, 2048).mean(dim=1).clone())
                taps["post_sum4"][l].append(h.reshape(S, 4, 2048).sum(dim=1).clone())
                taps["post_s0"][l].append(h[:, :2048].clone())
                taps["post_final_hc"][l].append(qr.gated_residual(h, *runner.final_hc).clone())
        last_h = qr.gated_residual(h[-1:], *runner.final_hc)
        return F.linear(last_h, runner.lm_head_w).squeeze(0)

    logits = forward_capture(prompt_ids)
    gen_ids = [int(logits.argmax().item())]
    for s in range(31):
        logits = forward_capture([gen_ids[-1]])
        gen_ids.append(int(logits.argmax().item()))
    print(f"Generated 32 tokens in {time.time()-t0:.1f}s: {tok.decode(gen_ids)!r}", flush=True)

    # Concatenate per-layer traces [prompt_len + 31, 2048]
    cat_taps = {nm: {l: torch.cat(vs, dim=0) for l, vs in ld.items()} for nm, ld in taps.items()}
    df = DFlash2GPU(DFLASH_DIR, runner.embed_w, runner.lm_head_w, device="cuda:0")

    L_0 = [19, 23, 27, 31, 35]
    L_p1 = [20, 24, 28, 32, 36]
    L_m1 = [18, 22, 26, 30, 34]

    configs = [
        ("attn_hc_in [20,24,28,32,36] (OURS) causal",   "attn_hc_in",    L_p1, True,  True),
        ("attn_hc_in [20,24,28,32,36] non-causal",      "attn_hc_in",    L_p1, False, True),
        ("attn_hc_in [20,24,28,32,36] unary-only",      "attn_hc_in",    L_p1, True,  False),
        ("attn_hc_in [19,23,27,31,35] (OFF-BY-1?) c",   "attn_hc_in",    L_0,  True,  True),
        ("attn_hc_in [19,23,27,31,35] non-causal",      "attn_hc_in",    L_0,  False, True),
        ("mlp_hc_in  [19,23,27,31,35] causal",          "mlp_hc_in",     L_0,  True,  True),
        ("post_mean4 [19,23,27,31,35] causal",          "post_mean4",    L_0,  True,  True),
        ("post_mean4 [19,23,27,31,35] non-causal",      "post_mean4",    L_0,  False, True),
        ("post_mean4 [18,22,26,30,34] causal",          "post_mean4",    L_m1, True,  True),
        ("post_sum4  [19,23,27,31,35] causal",          "post_sum4",     L_0,  True,  True),
        ("post_s0    [19,23,27,31,35] causal",          "post_s0",       L_0,  True,  True),
        ("post_final_hc [19,23,27,31,35] causal",       "post_final_hc", L_0,  True,  True),
        ("post_final_hc [18,22,26,30,34] causal",       "post_final_hc", L_m1, True,  True),
    ]
    print("\n=== DFlash2 B=8 Evaluation (32 tokens on reference prompt, BF16 weights) ===", flush=True)
    for label, nm, ls, caus, vit in configs:
        ctx = torch.cat([cat_taps[nm][l] for l in ls], dim=-1)
        al, stp, p0 = df.eval_sequence(ctx, gen_ids, len(prompt_ids), causal=caus, use_viterbi=vit)
        print(f"  {label:46s} | avg_AL={al:.2f} (steps={stp:2d}) | step0={[tok.decode([t]) for t in p0[:5]]}", flush=True)


if __name__ == "__main__":
    main()
