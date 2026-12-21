#!/usr/bin/env python3
"""Verify RadixArk/Qwen4-35B-A3B-Dflash2 exact math & target layer capture against Qwen4ReferenceRunner."""
import os
import json, math, sys, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "export"))
import qwen4_ref as qr

DFLASH_DIR = Path(os.environ.get("QWEN4_DFLASH_DIR", "./Qwen4-35B-A3B-Dflash2"))


def rms_norm_std(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)) * w.float()


def apply_rope_full(q: torch.Tensor, k: torch.Tensor, pos: torch.Tensor, theta: float = 1e7):
    # q: [S, Hq, 128], k: [S, Hk, 128]
    dim = q.shape[-1]
    inv = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
    freqs = pos.float().unsqueeze(-1) * inv.unsqueeze(0)
    cos = torch.cat([freqs.cos(), freqs.cos()], dim=-1).unsqueeze(1)
    sin = torch.cat([freqs.sin(), freqs.sin()], dim=-1).unsqueeze(1)
    def rot(x):
        x1, x2 = x[..., :dim//2], x[..., dim//2:]
        return x * cos + torch.cat([-x2, x1], dim=-1) * sin
    return rot(q), rot(k)


def grouped_conv_1d(x: torch.Tensor, delta: torch.Tensor, base: torch.Tensor, block_size: int = 8):
    # x: [S, 2048], delta: [S, 2, 128], base: [2, 2048]
    S = x.shape[0]
    blocks = x.reshape(S, 128, 16)
    coeffs = base.reshape(1, 2, 128, 16) + delta.unsqueeze(-1)
    out = coeffs[:, 0] * blocks
    pos = torch.arange(S) % block_size
    shifted = F.pad(blocks[:-1], (0, 0, 0, 0, 1, 0))
    out = out + coeffs[:, 1] * shifted * (pos >= 1).view(-1, 1, 1)
    return out.reshape(S, 2048)


class DFlash2Ref:
    def __init__(self, ckpt_dir: Path, embed_w: torch.Tensor, lm_head_w: torch.Tensor):
        self.cfg = json.loads((ckpt_dir / "config.json").read_text())
        st = load_file(str(ckpt_dir / "model.safetensors"))
        self.st = {k: v.float() for k, v in st.items()}
        self.embed_w = embed_w.float()
        self.lm_head_w = lm_head_w.float()
        self.mask_id = self.cfg["dflash_config"]["mask_token_id"]
        self.block_size = self.cfg["block_size"]

    @torch.no_grad()
    def draft_step(self, ctx_hidden_5l: torch.Tensor, anchor_id: int) -> list[int]:
        """ctx_hidden_5l: [ctx_len, 10240] -> returns 7 drafted token IDs (greedy + Viterbi selector)."""
        st = self.st
        ctx_len = ctx_hidden_5l.shape[0]
        # 1. Project context hidden states
        ctx_h = rms_norm_std(F.linear(ctx_hidden_5l, st["fc.weight"]), st["hidden_norm.weight"])
        ctx_pos = torch.arange(ctx_len, dtype=torch.long)

        # 2. Draft query embeddings: [anchor_id, MASK, ..., MASK] (len 8)
        B = self.block_size
        q_ids = [anchor_id] + [self.mask_id] * (B - 1)
        h = self.embed_w[q_ids].clone()  # [8, 2048]
        q_pos = torch.arange(ctx_len, ctx_len + B, dtype=torch.long)

        for l in range(5):
            p = f"layers.{l}."
            # Context K/V (notice: no conv on context, or directly k_proj/v_proj on ctx_h!)
            ck = rms_norm_std(F.linear(ctx_h, st[p + "self_attn.k_proj.weight"]).reshape(ctx_len, 2, 128),
                              st[p + "self_attn.k_norm.weight"])
            cv = F.linear(ctx_h, st[p + "self_attn.v_proj.weight"]).reshape(ctx_len, 2, 128)
            _, ck = apply_rope_full(ck, ck, ctx_pos)

            # Query block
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

            # Concat [ctx, q]
            k_all = torch.cat([ck, qk], dim=0).transpose(0, 1).repeat_interleave(8, dim=0)  # [16, ctx+B, 128]
            v_all = torch.cat([cv, qv], dim=0).transpose(0, 1).repeat_interleave(8, dim=0)
            scores = torch.matmul(qq.transpose(0, 1), k_all.transpose(-1, -2)) * (128.0 ** -0.5)
            # Causal mask on query block!
            q_p = torch.arange(ctx_len, ctx_len + B).unsqueeze(1)
            k_p = torch.arange(ctx_len + B).unsqueeze(0)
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
        # Positions 1..B-1 predict tokens +1..+7
        logits = F.linear(h[1:], self.lm_head_w)  # [7, V]
        unary_arg = logits.argmax(dim=-1).tolist()

        # Candidate selector Viterbi over top-16!
        top_vals, top_ids = torch.topk(logits, 16, dim=-1)  # [7, 16]
        sel_h = F.linear(h[1:], st["candidate_selector.hidden_projection.weight"])  # [7, 256]
        pred_cb = st["candidate_selector.predecessor_codebook"]
        succ_cb = st["candidate_selector.successor_codebook"]
        # Viterbi DP
        dp = torch.zeros(16)
        back = []
        for step in range(7):
            succ = succ_cb[top_ids[step]]  # [16, 256]
            if step == 0:
                pred = pred_cb[anchor_id].unsqueeze(0)  # [1, 256]
                edge = (pred * sel_h[0].unsqueeze(0)) @ succ.T  # [1, 16]
                dp = top_vals[0] + edge.squeeze(0)
                back.append(torch.zeros(16, dtype=torch.long))
            else:
                pred = pred_cb[top_ids[step - 1]]  # [16, 256]
                edge = (pred * sel_h[step].unsqueeze(0)) @ succ.T  # [16, 16]
                scores_mat = dp.unsqueeze(1) + top_vals[step].unsqueeze(0) + edge
                dp, bp = scores_mat.max(dim=0)
                back.append(bp)
        idx = int(dp.argmax().item())
        path = [0] * 7
        for step in range(6, -1, -1):
            path[step] = int(top_ids[step, idx].item())
            idx = int(back[step][idx].item())
        return unary_arg, path


def main():
    torch.set_num_threads(40)
    store = qr.SafetensorsStore(qr.MODEL_DIR)
    runner = qr.Qwen4ReferenceRunner(store, quant_mode="bf16")
    tok = qr.Tokenizer.from_file(str(qr.MODEL_DIR / "tokenizer-compat/tokenizer.json"))
    ids = tok.encode("<|im_start|>user\nWhat is your name?<|im_end|>\n<|im_start|>assistant\n", add_special_tokens=False).ids

    # Capture 3 candidate definitions at target layers [19, 23, 27, 31, 35] during prefill
    target_layers = [19, 23, 27, 31, 35]
    cap_mean, cap_s0, cap_mixed = {}, {}, {}

    runner.reset_state()
    S = len(ids)
    pos_ids = torch.arange(S, dtype=torch.long)
    runner.seq_pos = S
    h = runner.embed_w[ids].float().repeat(1, 4)
    for l in range(40):
        if l == 1:
            h = h + runner._run_ple(h, ids)
        d = runner.layers[l]
        x_in, inj = qr.gated_residual(h, *d["attn_hc"])
        blk = runner._run_linear_attn(l, x_in) if runner.layer_types[l] == "linear_attention" else runner._run_full_attn(l, x_in, pos_ids)
        h = h + (blk.unsqueeze(-2) * inj.unsqueeze(-1)).reshape(S, 8192)
        x_in, inj = qr.gated_residual(h, *d["mlp_hc"])
        blk = runner._run_moe(l, x_in)
        h = h + (blk.unsqueeze(-2) * inj.unsqueeze(-1)).reshape(S, 8192)
        if l in target_layers:
            cap_mean[l] = h.reshape(S, 4, 2048).mean(dim=1)
            cap_s0[l] = h[:, :2048]
            # Also try applying final hyper_connection_mixer or next layer's attn_hc
            nxt_in, _ = qr.gated_residual(h, *runner.layers[l + 1]["attn_hc"])
            cap_mixed[l] = nxt_in

    last_h = qr.gated_residual(h[-1:], *runner.final_hc)
    anchor_id = int(F.linear(last_h, runner.lm_head_w).argmax().item())
    # Ground truth next 7 tokens from short_bf16.f32
    bf_logits = np.fromfile(str(Path(os.environ.get("QWEN4_REF_DIR", "./qwen4_ref")) / "short_bf16.f32"), dtype=np.float32).reshape(-1, 248320)
    gt_next7 = [int(bf_logits[i].argmax()) for i in range(1, 8)]
    print(f"Anchor={anchor_id}, GT next 7={gt_next7} ({[tok.decode([t]) for t in gt_next7]})", flush=True)

    df = DFlash2Ref(DFLASH_DIR, runner.embed_w, runner.lm_head_w)
    for name, cap in [("mean_4streams", cap_mean), ("stream_0", cap_s0), ("next_attn_hc_mixed", cap_mixed)]:
        ctx = torch.cat([cap[l] for l in target_layers], dim=-1)
        unary, vit = df.draft_step(ctx, anchor_id)
        u_acc = 0
        for a, b in zip(unary, gt_next7):
            if a == b: u_acc += 1
            else: break
        v_acc = 0
        for a, b in zip(vit, gt_next7):
            if a == b: v_acc += 1
            else: break
        print(f"  [{name:20s}] unary_acc={u_acc}/7 {unary} | viterbi_acc={v_acc}/7 {vit} ({[tok.decode([t]) for t in vit]})", flush=True)


if __name__ == "__main__":
    main()
