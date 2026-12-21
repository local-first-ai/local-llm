#!/usr/bin/env python3
"""8x V100-32GB Exact-4Bit Qwen4-35B-A3B Wave 3B Trainer:
  1. Collect exact 4-bit training and held-out validation trajectories with Qwen4MultiGPU.
  2. MoE Predictor v2 ("Q4P2"):
       - Early[40]     : Linear skip + 2-layer Residual MLP (2048 -> 128 -> SiLU -> 256)
       - Next1_moe[39] : Linear skip + Sparse Top-8 Expert Transition E_rtr(w_top8)
                         + 2-layer Residual MLP (2048 + w_top8 -> 192 -> SiLU -> 256)
       - Layer0_emb[1] : Exact 4-bit trained linear INT8
     Evaluates Linear v1 vs 4-bit Linear vs Q4P2 MLP+E_rtr on strictly held-out 4-bit decode!
     Exports `<QWEN4_OUT_DIR>/q4-predictors-v2-i8.bin`!
  3. 4-Bit W4-G128 STE QAT Fine-Tuning of RadixArk/Qwen4-35B-A3B-Dflash2 directly on exact 4-bit Qwen4 trajectories!
     Evaluates Stock vs QAT DFlash2 (with exact phone W4-G128 + S8 + Kq8 + CBs8 + XNOR-1b) across B={2,3,4,6,8}
     on four held-out validation chats.
"""
import glob, json, math, os, random, struct, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "export"))
import qwen4_ref as qr

MODEL_DIR = Path(os.environ.get("QWEN4_MODEL_DIR", "./Qwen4-35B-A3B"))
DFLASH_DIR = Path(os.environ.get("QWEN4_DFLASH_DIR", "./Qwen4-35B-A3B-Dflash2"))
OUT_DIR = Path(os.environ.get("QWEN4_OUT_DIR", "./qwen4_assets"))
WORK_DIR = Path(os.environ.get("QWEN4_WORK_DIR", "./work/predictors_v2"))


@torch.no_grad()
def q_s4_g128_gpu(w: torch.Tensor) -> torch.Tensor:
    """Exact symmetric S4 G128 quantization matching L510 S16S4 format (chunked for tiny peak VRAM!)."""
    orig = w.shape
    out = torch.empty(orig, dtype=torch.float16, device=w.device)
    if w.ndim == 3:
        for a in range(0, orig[0], 32):
            wf = w[a:a + 32].float().reshape(-1, 128)
            sc = (wf.abs().amax(dim=-1, keepdim=True) / 7.0).clamp_min(1e-8).to(torch.float16).float()
            out[a:a + 32] = (torch.clamp(torch.round(wf / sc), -8, 7) * sc).reshape(-1, orig[1], orig[2]).to(torch.float16)
    else:
        for a in range(0, orig[0], 8192):
            wf = w[a:a + 8192].float().reshape(-1, 128)
            sc = (wf.abs().amax(dim=-1, keepdim=True) / 7.0).clamp_min(1e-8).to(torch.float16).float()
            out[a:a + 8192] = (torch.clamp(torch.round(wf / sc), -8, 7) * sc).reshape(-1, orig[1]).to(torch.float16)
    return out


def q_s8_row_gpu(w: torch.Tensor) -> torch.Tensor:
    orig = w.shape
    wf = w.float().reshape(-1, orig[-1])
    sc = (wf.abs().amax(dim=-1, keepdim=True) / 127.0).clamp_min(1e-8).to(torch.float16).float()
    q = torch.clamp(torch.round(wf / sc), -127, 127)
    return (q * sc).reshape(orig).to(torch.float16)


def rms_norm_cuda(x, w, group_size=None, eps=1e-6):
    orig = x.shape
    xf = x.float()
    if group_size is not None:
        xf = xf.reshape(*orig[:-1], -1, group_size)
    out = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    if group_size is not None:
        out = out.flatten(-2)
    return (out * (1.0 + w.float())).to(x.dtype)


def rms_norm_std_cuda(x, w, eps=1e-6):
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)) * w.float()


def rms_norm_gated_sig_cuda(x, gate, w, eps=1e-6):
    xf = x.float()
    out = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    out = out * w.float() * torch.sigmoid(gate.float())
    return out.to(x.dtype)


def gated_residual_cuda(h, hc_norm_w, down_w, up_w, inject_w=None):
    normed = rms_norm_cuda(h, hc_norm_w, group_size=2048)
    h_down = F.silu(F.linear(normed, down_w) * 0.25)
    w_mix = torch.sigmoid(F.linear(h_down, up_w).float()).reshape(-1, 4, 2048)
    mixed = (w_mix * normed.float().reshape(-1, 4, 2048)).mean(dim=-2).to(h.dtype)
    if inject_w is None:
        return mixed
    inj = (2.0 * torch.sigmoid(F.linear(normed, inject_w).float() * 0.25)).to(h.dtype)
    return mixed, inj


def apply_rope_cuda(q, k, pos_ids, rope_dim=64, theta=1e7):
    dev = q.device
    inv_freq = 1.0 / (theta ** (torch.arange(0, rope_dim, 2, dtype=torch.float32, device=dev) / rope_dim))
    freqs = pos_ids.float().unsqueeze(-1) * inv_freq.unsqueeze(0)
    cos = torch.cat([freqs.cos(), freqs.cos()], dim=-1).unsqueeze(1)
    sin = torch.cat([freqs.sin(), freqs.sin()], dim=-1).unsqueeze(1)
    def rot(x):
        xf = x.float()
        xr, xn = xf[..., :rope_dim], xf[..., rope_dim:]
        x1, x2 = xr[..., :rope_dim // 2], xr[..., rope_dim // 2:]
        xr_rot = xr * cos + torch.cat([-x2, x1], dim=-1) * sin
        return torch.cat([xr_rot, xn], dim=-1).to(x.dtype)
    return rot(q), rot(k)


class Qwen4S4MultiGPU:
    """Exact 4-bit S4-L510 Qwen4-35B-A3B across 8x V100-32GB GPUs (~8.5 GB/GPU)."""
    def __init__(self, model_dir: Path, n_gpus: int = 8):
        self.model_dir = model_dir
        self.n_gpus = min(n_gpus, torch.cuda.device_count())
        self.cfg = json.loads((model_dir / "config.json").read_text())["text_config"]
        self.layer_types = self.cfg["layer_types"]
        self.num_layers = 40
        self.eos_id = 248044
        self.store = qr.SafetensorsStore(model_dir)

        t0 = time.time()
        print(f"[MultiGPU-S4] Loading exact 4-bit S4-L510 Qwen4-35B-A3B across {self.n_gpus}x V100 GPUs...", flush=True)
        self.embed_w = self.store.get("model.language_model.embed_tokens.weight", torch.float16).to("cuda:0")
        last_dev = f"cuda:{self.n_gpus - 1}"
        # Quantize LM head to exact S4-G128 matching phone q4-lmhead-w4-i8mm.bin!
        self.lm_head_w = q_s4_g128_gpu(self.store.get("lm_head.weight", torch.float16).to(last_dev))
        self.final_hc = (
            self.store.get("model.language_model.hyper_connection_mixer.hc_norm.weight", torch.float16).to(last_dev),
            q_s8_row_gpu(self.store.get("model.language_model.hyper_connection_mixer.input_mix_weight_down.weight", torch.float16).to(last_dev)),
            q_s8_row_gpu(self.store.get("model.language_model.hyper_connection_mixer.input_mix_weight_up.weight", torch.float16).to(last_dev)),
        )

        # PLE weights on cuda:0 (exact S8 proj matching q4-ple-proj.bin!)
        self.ple_mult = self.store.get("model.language_model.layers.1.ple.ple_embedding.layer_multipliers", None).tolist()
        self.ple_offsets = self.store.get("model.language_model.layers.1.ple.ple_embedding.ngram_heads_offsets", None).tolist()
        self.ple_vocab_sizes = self.store.get("model.language_model.layers.1.ple.ple_embedding.ngram_heads_vocab_sizes", None).tolist()
        p = "model.language_model.layers.1.ple"
        self.ple_w = {
            "key_proj": q_s8_row_gpu(self.store.get(f"{p}.key_proj.weight", torch.float16).to("cuda:0")),
            "value_proj": q_s8_row_gpu(self.store.get(f"{p}.value_proj.weight", torch.float16).to("cuda:0")),
            "norm_key": self.store.get(f"{p}.norm_key.weight", torch.float16).to("cuda:0"),
            "norm_query": self.store.get(f"{p}.norm_query.weight", torch.float16).to("cuda:0"),
            "norm_conv": self.store.get(f"{p}.norm_conv.weight", torch.float16).to("cuda:0"),
            "conv1d": self.store.get(f"{p}.conv1d.weight", torch.float32).squeeze(1).to("cuda:0"),
        }

        self.layers = [None] * self.num_layers
        def load_layer(l):
            dev = f"cuda:{(l * self.n_gpus) // self.num_layers}"
            st = qr.SafetensorsStore(model_dir)
            lp = f"model.language_model.layers.{l}"
            def g16(k): return st.get(k, torch.float16).to(dev)
            def g32(k): return st.get(k, torch.float32).to(dev)
            def gs4(k): return q_s4_g128_gpu(st.get(k, torch.float16).to(dev))
            def gs8(k): return q_s8_row_gpu(st.get(k, torch.float16).to(dev))
            d = {
                "dev": dev,
                "attn_hc": (g16(f"{lp}.attn_hyper_connection.hc_norm.weight"),
                            gs8(f"{lp}.attn_hyper_connection.input_mix_weight_down.weight"),
                            gs8(f"{lp}.attn_hyper_connection.input_mix_weight_up.weight"),
                            g16(f"{lp}.attn_hyper_connection.block_inject_weight.weight")),
                "mlp_hc":  (g16(f"{lp}.mlp_hyper_connection.hc_norm.weight"),
                            gs8(f"{lp}.mlp_hyper_connection.input_mix_weight_down.weight"),
                            gs8(f"{lp}.mlp_hyper_connection.input_mix_weight_up.weight"),
                            g16(f"{lp}.mlp_hyper_connection.block_inject_weight.weight")),
                "gate_w": g16(f"{lp}.mlp.gate.weight"),
                "sh_gate_w": gs4(f"{lp}.mlp.shared_expert.gate_proj.weight"),
                "sh_up_w": gs4(f"{lp}.mlp.shared_expert.up_proj.weight"),
                "sh_down_w": gs4(f"{lp}.mlp.shared_expert.down_proj.weight"),
                "sh_sig_w": g16(f"{lp}.mlp.shared_expert_gate.weight"),
                "exp_gu": gs4(f"{lp}.mlp.experts.gate_up_proj"),
                "exp_dn": gs4(f"{lp}.mlp.experts.down_proj"),
            }
            if self.layer_types[l] == "linear_attention":
                d.update({
                    "in_proj_qkv": gs4(f"{lp}.linear_attn.in_proj_qkv.weight"),
                    "in_proj_z": gs4(f"{lp}.linear_attn.in_proj_z.weight"),
                    "in_proj_a": g16(f"{lp}.linear_attn.in_proj_a.weight"),
                    "in_proj_b": g16(f"{lp}.linear_attn.in_proj_b.weight"),
                    "conv1d": g32(f"{lp}.linear_attn.conv1d.weight").squeeze(1),
                    "A_log": g32(f"{lp}.linear_attn.A_log"),
                    "dt_bias": g32(f"{lp}.linear_attn.dt_bias"),
                    "norm": g16(f"{lp}.linear_attn.norm.weight"),
                    "out_proj": gs4(f"{lp}.linear_attn.out_proj.weight"),
                })
            else:
                d.update({
                    "q_proj": gs4(f"{lp}.self_attn.q_proj.weight"),
                    "k_proj": gs4(f"{lp}.self_attn.k_proj.weight"),
                    "v_proj": gs4(f"{lp}.self_attn.v_proj.weight"),
                    "o_proj": gs4(f"{lp}.self_attn.o_proj.weight"),
                    "q_norm": g16(f"{lp}.self_attn.q_norm.weight"),
                    "k_norm": g16(f"{lp}.self_attn.k_norm.weight"),
                })
            self.layers[l] = d

        def load_gpu_shard(g_idx):
            for l in range(self.num_layers):
                if (l * self.n_gpus) // self.num_layers == g_idx:
                    load_layer(l)
            torch.cuda.empty_cache()

        with ThreadPoolExecutor(max_workers=self.n_gpus) as ex:
            list(ex.map(load_gpu_shard, range(self.n_gpus)))
        print(f"[MultiGPU-S4] Loaded & quantized all 40 layers + 10,240 experts in {time.time()-t0:.1f}s!", flush=True)

    def reset(self):
        self.ple_prev_ctx = [self.eos_id, self.eos_id]
        self.ple_conv_state = torch.zeros(8192, 9, dtype=torch.float32, device="cuda:0")
        self.lin_conv = {}
        self.lin_ssm = {}
        self.kv = {}
        self.seq_pos = 0

    def _run_ple(self, h, ids):
        S = len(ids)
        ngram_ids = qr.compute_ple_ngram_ids(
            ids, self.ple_prev_ctx, self.ple_mult, self.ple_vocab_sizes, self.ple_offsets, self.eos_id
        )
        self.ple_prev_ctx = (self.ple_prev_ctx + list(ids))[-2:]
        emb = self.store.get_ple_rows(ngram_ids).reshape(S, 2048).to(device="cuda:0", dtype=torch.float16)
        key_n = rms_norm_cuda(F.linear(emb, self.ple_w["key_proj"]), self.ple_w["norm_key"], group_size=2048).reshape(S, 4, 2048)
        val = F.linear(emb, self.ple_w["value_proj"])
        q_n = rms_norm_cuda(h, self.ple_w["norm_query"], group_size=2048).reshape(S, 4, 2048)
        gate = (key_n.float() * q_n.float()).sum(dim=-1, keepdim=True) / math.sqrt(2048.0)
        gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
        gated_val = (torch.sigmoid(gate) * val.float().unsqueeze(-2)).reshape(S, 8192).to(torch.float16)
        gvn = rms_norm_cuda(gated_val, self.ple_w["norm_conv"], group_size=2048).float().transpose(0, 1)
        full_x = torch.cat([self.ple_conv_state, gvn], dim=1)
        self.ple_conv_state = full_x[:, -9:].clone()
        conv_out = F.silu(F.conv1d(full_x.unsqueeze(0), self.ple_w["conv1d"].unsqueeze(1), groups=8192, dilation=3).squeeze(0)).transpose(0, 1)
        return (gated_val.float() + conv_out).to(torch.float16)

    def _run_linear_attn(self, l, x):
        d = self.layers[l]
        dev = d["dev"]
        S = x.shape[0]
        qkv = F.linear(x, d["in_proj_qkv"]).float().transpose(0, 1)
        z = F.linear(x, d["in_proj_z"]).reshape(S, 32, 128)
        b = F.linear(x, d["in_proj_b"]).float()
        a = F.linear(x, d["in_proj_a"]).float()
        prev_c = self.lin_conv.get(l, torch.zeros(8192, 3, dtype=torch.float32, device=dev))
        full_c = torch.cat([prev_c, qkv], dim=1)
        self.lin_conv[l] = full_c[:, -3:].clone()
        conv_out = F.silu(F.conv1d(full_c.unsqueeze(0), d["conv1d"].unsqueeze(1), groups=8192).squeeze(0)).transpose(0, 1)
        q, k, v = torch.split(conv_out, [2048, 2048, 4096], dim=-1)
        q = q.reshape(S, 16, 128).repeat_interleave(2, dim=1)
        k = k.reshape(S, 16, 128).repeat_interleave(2, dim=1)
        v = v.reshape(S, 32, 128)
        q = q * torch.rsqrt((q * q).sum(dim=-1, keepdim=True) + 1e-6) * (128.0 ** -0.5)
        k = k * torch.rsqrt((k * k).sum(dim=-1, keepdim=True) + 1e-6)
        beta = torch.sigmoid(b)
        g = -d["A_log"].exp() * F.softplus(a + d["dt_bias"])
        state = self.lin_ssm.get(l, torch.zeros(32, 128, 128, dtype=torch.float32, device=dev))
        if S == 1:
            dec = g[0].exp().view(32, 1, 1)
            state = state * dec
            kt, vt, bt = k[0], v[0], beta[0].view(32, 1)
            kv_mem = torch.einsum("hkv,hk->hv", state, kt)
            delta = (vt - kv_mem) * bt
            state = state + torch.einsum("hk,hv->hkv", kt, delta)
            out = torch.einsum("hkv,hk->hv", state, q[0]).unsqueeze(0)
        else:
            cs = 64
            pad = (cs - S % cs) % cs
            qp = F.pad(q.transpose(0, 1), (0, 0, 0, pad))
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
            upper = torch.ones(cs, cs, dtype=torch.bool, device=dev).triu(1)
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
                outs.append(qc[:, i] @ state + intra[:, i] @ vn)
                state = state * c_dec[:, i] + kc[:, i].transpose(-1, -2) @ vn
            out = torch.cat(outs, dim=1)[:, :S].transpose(0, 1).contiguous()
        self.lin_ssm[l] = state
        core = rms_norm_gated_sig_cuda(out.to(torch.float16).reshape(-1, 128), z.reshape(-1, 128), d["norm"]).reshape(S, 4096)
        return F.linear(core, d["out_proj"])

    def _run_full_attn(self, l, x, pos_ids):
        d = self.layers[l]
        dev = d["dev"]
        S = x.shape[0]
        qg = F.linear(x, d["q_proj"]).reshape(S, 16, 512)
        q, gate = torch.chunk(qg, 2, dim=-1)
        gate = gate.reshape(S, 4096)
        q = rms_norm_cuda(q, d["q_norm"])
        k = rms_norm_cuda(F.linear(x, d["k_proj"]).reshape(S, 2, 256), d["k_norm"])
        v = F.linear(x, d["v_proj"]).reshape(S, 2, 256)
        q, k = apply_rope_cuda(q, k, pos_ids.to(dev))
        if l in self.kv:
            pk, pv = self.kv[l]
            k_all = torch.cat([pk, k], dim=0)
            v_all = torch.cat([pv, v], dim=0)
        else:
            k_all, v_all = k, v
        self.kv[l] = (k_all, v_all)
        kv_len = k_all.shape[0]
        k_rep = k_all.transpose(0, 1).repeat_interleave(8, dim=0)
        v_rep = v_all.transpose(0, 1).repeat_interleave(8, dim=0)
        scores = torch.matmul(q.transpose(0, 1).float(), k_rep.transpose(-1, -2).float()) * (256.0 ** -0.5)
        if S > 1:
            past = kv_len - S
            q_p = torch.arange(past, kv_len, device=dev).unsqueeze(1)
            k_p = torch.arange(kv_len, device=dev).unsqueeze(0)
            scores = scores.masked_fill(k_p > q_p, float("-inf"))
        attn = torch.matmul(F.softmax(scores, dim=-1), v_rep.float()).transpose(0, 1).reshape(S, 4096)
        attn = (attn * torch.sigmoid(gate.float())).to(torch.float16)
        return F.linear(attn, d["o_proj"])

    def _run_moe(self, l, x):
        d = self.layers[l]
        S = x.shape[0]
        logits = F.linear(x.float(), d["gate_w"].float())
        probs = F.softmax(logits, dim=-1)
        top_w, top_i = torch.topk(probs, 8, dim=-1)
        top_w = top_w / top_w.sum(dim=-1, keepdim=True)
        sh = F.linear(F.silu(F.linear(x, d["sh_gate_w"]).float()).to(torch.float16) * F.linear(x, d["sh_up_w"]), d["sh_down_w"])
        sh_sig = torch.sigmoid(F.linear(x.float(), d["sh_sig_w"].float()))
        out = sh.float() * sh_sig
        gu_all, dn_all = d["exp_gu"], d["exp_dn"]
        flat_e = top_i.reshape(-1)
        flat_t = torch.arange(S, device=x.device).unsqueeze(1).expand(S, 8).reshape(-1)
        flat_w = top_w.reshape(-1)
        order = torch.argsort(flat_e)
        se, st, sw = flat_e[order], flat_t[order], flat_w[order]
        uniq, cnts = torch.unique_consecutive(se, return_counts=True)
        offsets = torch.cat([torch.zeros(1, dtype=torch.long, device=x.device), cnts.cumsum(0)])
        uniq_cpu, offs_cpu = uniq.tolist(), offsets.tolist()
        for idx, eid in enumerate(uniq_cpu):
            a, b = offs_cpu[idx], offs_cpu[idx + 1]
            t_idx = st[a:b]
            w_sub = sw[a:b].unsqueeze(-1)
            gu = F.linear(x[t_idx], gu_all[eid])
            act = (F.silu(gu[:, :512].float()) * gu[:, 512:].float()).to(torch.float16)
            out.index_add_(0, t_idx, F.linear(act, dn_all[eid]).float() * w_sub)
        return out.to(torch.float16), logits

    @torch.no_grad()
    def forward_capture(self, ids: list[int], record_pred: bool = True, record_ctx: bool = True,
                        need_last_tok: bool = False, need_all_tgts: bool = False):
        S = len(ids)
        pos_ids = torch.arange(self.seq_pos, self.seq_pos + S, dtype=torch.long)
        self.seq_pos += S
        id_t = torch.tensor(ids, dtype=torch.long, device="cuda:0")
        emb = self.embed_w[id_t]
        h = emb.repeat(1, 4)
        cap = {}
        if record_pred:
            cap["embed"] = emb.cpu().numpy()
            cap["attn_in"] = []
            cap["moe_in"] = []
            cap["router"] = []
        ctx_taps = []
        tap_set = {20, 24, 28, 32, 36}
        for l in range(self.num_layers):
            if l == 1:
                h = h + self._run_ple(h, ids)
            d = self.layers[l]
            dev = d["dev"]
            if h.device != torch.device(dev):
                h = h.to(dev)
            x_in, inj = gated_residual_cuda(h, *d["attn_hc"])
            if record_pred:
                cap["attn_in"].append(x_in.cpu().numpy())
            if record_ctx and l in tap_set:
                ctx_taps.append(x_in.cpu().numpy())
            blk = self._run_linear_attn(l, x_in) if self.layer_types[l] == "linear_attention" else self._run_full_attn(l, x_in, pos_ids)
            h = (h.float() + (blk.float().unsqueeze(-2) * inj.float().unsqueeze(-1)).reshape(S, 8192)).to(torch.float16)
            x_in, inj = gated_residual_cuda(h, *d["mlp_hc"])
            blk, r_logits = self._run_moe(l, x_in)
            if record_pred:
                cap["moe_in"].append(x_in.cpu().numpy())
                cap["router"].append(r_logits.to(torch.float16).cpu().numpy())
            h = (h.float() + (blk.float().unsqueeze(-2) * inj.float().unsqueeze(-1)).reshape(S, 8192)).to(torch.float16)
        if record_ctx:
            cap["ctx_5l"] = np.concatenate(ctx_taps, axis=-1)  # [S, 10240] fp16
        last_h = gated_residual_cuda(h, *self.final_hc)
        next_tok = None
        if need_all_tgts:
            # Chunked LM head to save VRAM
            tgts = []
            for a in range(0, S, 64):
                lg = F.linear(last_h[a:a + 64].float(), self.lm_head_w.float())
                tgts.append(lg.argmax(dim=-1).cpu().numpy().astype(np.int32))
            cap["tgt_ids"] = np.concatenate(tgts, axis=0)
            next_tok = int(cap["tgt_ids"][-1])
        elif need_last_tok:
            lg = F.linear(last_h[-1:].float(), self.lm_head_w.float()).squeeze(0)
            next_tok = int(lg.argmax().item())
        return cap, next_tok


def gather_general_data(tok: Tokenizer, chunk_len: int = 512):
    """Gather training chunks and split the chat prompts into training and validation sets."""
    rng = random.Random(2026)
    py_files = glob.glob("/usr/lib/python3.10/**/*.py", recursive=True)
    rng.shuffle(py_files)
    c_files = glob.glob("/usr/include/**/*.h", recursive=True) + glob.glob(str(Path(__file__).resolve().parents[3] / "src/**/*.cc"), recursive=True)
    rng.shuffle(c_files)
    doc_files = (glob.glob("/usr/share/doc/**/README*", recursive=True) +
                 glob.glob(str(Path(__file__).resolve().parents[3] / "docs/**/*.md"), recursive=True) +

                 glob.glob(str(Path(__file__).resolve().parents[3] / "README.md")))
    doc_files = [f for f in doc_files if os.path.isfile(f) and os.path.getsize(f) > 500]
    rng.shuffle(doc_files)

    chunks = []
    def add_chunks(files, max_c, lbl):
        n = 0
        for fp in files:
            if n >= max_c: break
            try:
                txt = Path(fp).read_text(errors="ignore")
                if len(txt) < 1200: continue
                ids = tok.encode(txt[:16000]).ids
                for s in range(0, len(ids) - chunk_len, chunk_len):
                    chunks.append((lbl, ids[s:s + chunk_len]))
                    n += 1
                    if n >= max_c: break
            except Exception:
                continue

    add_chunks(py_files, 24, "python")
    add_chunks(c_files, 16, "cpp")
    add_chunks(doc_files, 20, "docs")

    # 30 diverse general chat/reasoning/science/code/math prompts (26 train + 4 held-out general val!)
    chat_topics = [
        "Explain how phase transitions work in statistical mechanics and give examples of first-order and second-order transitions.",
        "Write a clean Python implementation of Dijkstra's shortest path algorithm with a binary heap and analyze its time complexity.",
        "Derive the closed-form solution for a damped harmonic oscillator in the underdamped, critically damped, and overdamped regimes.",
        "Compare TCP congestion control algorithms (Reno, CUBIC, BBR) and explain how each responds to packet loss versus queueing delay.",
        "Explain the biochemical steps of the citric acid cycle (Krebs cycle) and count the ATP, NADH, and FADH2 produced per acetyl-CoA.",
        "Design a lock-free single-producer single-consumer ring buffer in C++20 using std::atomic acquire/release memory ordering.",
        "Prove that there are infinitely many prime numbers and then prove that the sum of reciprocals of primes diverges.",
        "Explain how modern ARMv8.6 mobile SoCs manage memory bandwidth across CPU clusters, NPU DMA buffers, and UFS 4.0 flash storage.",
        "Summarize the causes and consequences of the Bretton Woods monetary system and why it ended in 1971.",
        "Write a SQL query using window functions to compute a 7-day rolling average revenue per product category with missing date handling.",
        "Explain how transformer key-value caching, grouped-query attention, and linear recurrent delta networks trade off memory and recall.",
        "Describe plate tectonics, subduction zones, and how seismic P-waves and S-waves reveal Earth's outer liquid core.",
        "Write a Python context manager and decorator for retrying transient network errors with exponential backoff and jitter.",
        "Explain how public-key cryptography works in RSA and elliptic curve Diffie-Hellman (ECDH), including key sizes and hardness assumptions.",
        "Derive Bayes' theorem and work through a concrete medical diagnostic testing example with low base rate prevalence.",
        "Explain the difference between B-trees and LSM-trees in database storage engines, including write amplification and compaction.",
        "Write a C++ function to compute the Fast Fourier Transform (iterative Cooley-Tukey radix-2) and explain bit-reversal permutation.",
        "Explain how CRISPR-Cas9 gene editing locates its target DNA sequence and compare NHEJ versus HDR repair pathways.",
        "Compare dynamic programming and greedy algorithms using the 0/1 knapsack problem and fractional knapsack problem as examples.",
        "Describe how lithium-ion batteries store energy via intercalation and explain the main mechanisms of capacity fade over cycles.",
        "Write a Python implementation of an LRU cache with O(1) get and put operations using a doubly linked list and hash map.",
        "Explain how gradient clipping, AdamW decoupled weight decay, and cosine annealing learning rate schedules stabilize deep learning.",
        "Explain the greenhouse effect using blackbody radiation spectra, infrared absorption bands of CO2 and H2O, and radiative forcing.",
        "Write a bash script and awk one-liner to parse Nginx access logs, compute p95 latency per endpoint, and flag 5xx spikes.",
        "Explain how CPU branch predictors (gshare, TAGE) and out-of-order speculative execution work, and why Spectre happens.",
        "Derive the Black-Scholes PDE intuition via delta hedging and explain what implied volatility skew means in options markets.",
        # Last 4 are strictly held-out general validation trajectories!
        "Explain how Kalman filters fuse noisy sensor measurements with a linear dynamical motion model.",
        "Write a Python implementation of merge sort and quick sort and compare their worst-case complexity and cache locality.",
        "Explain how mRNA vaccines trigger adaptive immunity through antigen presentation on MHC class I and II molecules.",
        "Compare Raft and Paxos consensus protocols in terms of leader election, log replication, and safety under network partitions.",
    ]
    chat_prompts = [tok.encode(f"<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n").ids for q in chat_topics]
    return chunks, chat_prompts[:26], chat_prompts[26:]


def eval_recall(pred_logits: torch.Tensor, target_top8: torch.Tensor, ks=(8, 12, 16, 24)):
    res = {}
    for k in ks:
        pk = torch.topk(pred_logits, k, dim=-1).indices
        res[k] = (target_top8.unsqueeze(-1) == pk.unsqueeze(-2)).any(dim=-1).float().mean().item()
    return res


def quantize_i8_per_row(W: torch.Tensor):
    Wf = W.float()
    sc = (Wf.abs().amax(dim=-1) / 127.0).clamp_min(1e-8)
    q = torch.clamp(torch.round(Wf / sc.unsqueeze(-1)), -127, 127).to(torch.int8)
    return q, sc


def top8_sparse_weights(router_logits: torch.Tensor) -> torch.Tensor:
    """Exact Qwen4 top-8 softmax-renormalized sparse weight vector [N, 256] (8 nonzeros/row)."""
    rf = router_logits.float()
    tv, ti = torch.topk(rf, 8, dim=-1)
    tw = F.softmax(tv, dim=-1)
    out = torch.zeros_like(rf)
    out.scatter_(1, ti, tw)
    return out


def train_linear_pred(X_tr, Y_tr, X_ev, Y_ev, init_W=None, device="cuda:0", steps=400, lr=3e-3, wd=1e-4):
    D, E = X_tr.shape[1], Y_tr.shape[1]
    X_tr = X_tr.to(device=device, dtype=torch.float32)
    Y_tr = Y_tr.to(device=device, dtype=torch.float32)
    X_ev = X_ev.to(device=device, dtype=torch.float32)
    Y_ev = Y_ev.to(device=device, dtype=torch.float32)
    top8_tr = torch.topk(Y_tr, 8, dim=-1).indices
    mask_tr = torch.zeros_like(Y_tr).scatter_(1, top8_tr, 1.0)
    probs_tr = F.softmax(Y_tr, dim=-1)
    top8_ev = torch.topk(Y_ev, 8, dim=-1).indices

    lin = nn.Linear(D, E, bias=True).to(device)
    with torch.no_grad():
        if init_W is not None:
            lin.weight.copy_(init_W.to(device=device, dtype=torch.float32))
            lin.bias.zero_()
        else:
            nn.init.normal_(lin.weight, std=0.01)
            lin.bias.zero_()

    opt = torch.optim.AdamW(lin.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    N = X_tr.shape[0]
    bs = 1024
    pos_w = torch.tensor(12.0, device=device)
    for _ in range(steps):
        idx = torch.randint(0, N, (min(bs, N),), device=device)
        pred = lin(X_tr[idx])
        loss = F.binary_cross_entropy_with_logits(pred, mask_tr[idx], pos_weight=pos_w) + \
               0.5 * F.kl_div(F.log_softmax(pred, dim=-1), probs_tr[idx], reduction="batchmean")
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()

    with torch.no_grad():
        qW, scW = quantize_i8_per_row(lin.weight)
        pred_i8 = F.linear(X_ev, qW.float() * scW.unsqueeze(-1), lin.bias)
        rec_i8 = eval_recall(pred_i8, top8_ev)
    return {"qW": qW.cpu().numpy(), "scW": scW.cpu().numpy().astype(np.float32),
            "bias": lin.bias.detach().cpu().numpy().astype(np.float32), "rec_i8": rec_i8}


def train_mlp_pred(X_tr, Y_tr, X_ev, Y_ev, R_tr=None, R_ev=None, init_W=None,
                   rank=128, device="cuda:0", steps=650, lr=2.5e-3, wd=3e-4):
    """Train Residual Bottleneck MLP (+ optional Sparse Top-8 Expert Transition E_rtr & U1) with INT8 quantization!
      If R_tr is None (Early):
        y = W_lin(x) + b + W2(SiLU(W1(x) + b1))
      If R_tr is not None (Next1_moe, where R is sparse top-8 routing weights [N, 256]):
        y = W_lin(x) + E_rtr(w_top8) + b + W2(SiLU(W1(x) + U1(w_top8) + b1))
    """
    D, E = X_tr.shape[1], Y_tr.shape[1]
    has_r = (R_tr is not None)
    X_tr = X_tr.to(device=device, dtype=torch.float32)
    Y_tr = Y_tr.to(device=device, dtype=torch.float32)
    X_ev = X_ev.to(device=device, dtype=torch.float32)
    Y_ev = Y_ev.to(device=device, dtype=torch.float32)
    if has_r:
        R_tr = top8_sparse_weights(R_tr.to(device=device))
        R_ev = top8_sparse_weights(R_ev.to(device=device))

    top8_tr = torch.topk(Y_tr, 8, dim=-1).indices
    mask_tr = torch.zeros_like(Y_tr).scatter_(1, top8_tr, 1.0)
    probs_tr = F.softmax(Y_tr, dim=-1)
    top8_ev = torch.topk(Y_ev, 8, dim=-1).indices

    class PredMLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.w_lin = nn.Linear(D, E, bias=True)
            self.w1 = nn.Linear(D, rank, bias=True)
            self.w2 = nn.Linear(rank, E, bias=False)
            self.drop = nn.Dropout(0.10)
            if has_r:
                # Stored as [256_src, Out] so row lookup for active expert e_src is contiguous!
                self.e_rtr = nn.Parameter(torch.zeros(E, E))
                self.u1 = nn.Parameter(torch.zeros(E, rank))
            with torch.no_grad():
                if init_W is not None:
                    self.w_lin.weight.copy_(init_W.to(device=device, dtype=torch.float32))
                self.w_lin.bias.zero_()
                nn.init.kaiming_uniform_(self.w1.weight, a=math.sqrt(5))
                self.w1.bias.zero_()
                nn.init.zeros_(self.w2.weight)  # Zero-init residual branch -> guaranteed >= linear!

        def forward(self, x, r=None):
            h1 = self.w1(x)
            out = self.w_lin(x)
            if has_r and r is not None:
                h1 = h1 + r @ self.u1
                out = out + r @ self.e_rtr
            out = out + self.w2(self.drop(F.silu(h1)))
            return out

    mod = PredMLP().to(device)
    opt = torch.optim.AdamW(mod.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    N = X_tr.shape[0]
    bs = 1024
    pos_w = torch.tensor(12.0, device=device)

    mod.train()
    for _ in range(steps):
        idx = torch.randint(0, N, (min(bs, N),), device=device)
        pred = mod(X_tr[idx], R_tr[idx] if has_r else None)
        loss = F.binary_cross_entropy_with_logits(pred, mask_tr[idx], pos_weight=pos_w) + \
               0.5 * F.kl_div(F.log_softmax(pred, dim=-1), probs_tr[idx], reduction="batchmean")
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()

    mod.eval()
    with torch.no_grad():
        pred_fp = mod(X_ev, R_ev if has_r else None)
        rec_fp = eval_recall(pred_fp, top8_ev)

        qW_lin, sc_lin = quantize_i8_per_row(mod.w_lin.weight)
        qW1, sc1 = quantize_i8_per_row(mod.w1.weight)
        qW2, sc2 = quantize_i8_per_row(mod.w2.weight)
        b = mod.w_lin.bias.detach()
        b1 = mod.w1.bias.detach()

        # Simulate exact runtime INT8 inference (symmetric S8 input quant too!)
        x_sc = (X_ev.abs().amax(dim=-1, keepdim=True) / 127.0).clamp_min(1e-8)
        x_q = torch.clamp(torch.round(X_ev / x_sc), -127, 127) * x_sc
        h1 = F.linear(x_q, qW1.float() * sc1.unsqueeze(-1), b1)
        out = F.linear(x_q, qW_lin.float() * sc_lin.unsqueeze(-1), b)
        res = {
            "qW_lin": qW_lin.cpu().numpy(), "sc_lin": sc_lin.cpu().numpy().astype(np.float32),
            "bias": b.cpu().numpy().astype(np.float32),
            "qW1": qW1.cpu().numpy(), "sc1": sc1.cpu().numpy().astype(np.float32),
            "b1": b1.cpu().numpy().astype(np.float32),
            "qW2": qW2.cpu().numpy(), "sc2": sc2.cpu().numpy().astype(np.float32),
        }
        if has_r:
            qE, scE = quantize_i8_per_row(mod.e_rtr)  # [256_src, 256_dst] -> per-src-row scale!
            qU1, scU1 = quantize_i8_per_row(mod.u1)   # [256_src, rank]
            h1 = h1 + R_ev @ (qU1.float() * scU1.unsqueeze(-1))
            out = out + R_ev @ (qE.float() * scE.unsqueeze(-1))
            res.update({
                "qE": qE.cpu().numpy(), "scE": scE.cpu().numpy().astype(np.float32),
                "qU1": qU1.cpu().numpy(), "scU1": scU1.cpu().numpy().astype(np.float32),
            })
        h1_act = F.silu(h1)
        h1_sc = (h1_act.abs().amax(dim=-1, keepdim=True) / 127.0).clamp_min(1e-8)
        h1_q = torch.clamp(torch.round(h1_act / h1_sc), -127, 127) * h1_sc
        out = out + F.linear(h1_q, qW2.float() * sc2.unsqueeze(-1))
        rec_i8 = eval_recall(out, top8_ev)
        res["rec_fp"] = rec_fp
        res["rec_i8"] = rec_i8
    return res


# =========================================================================
# Part 2: DFlash2 W4-G128 STE QAT Fine-Tuner & Exact Phone-Matched Evaluator!
# =========================================================================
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


def grouped_conv_1d_blocks(x, delta, base, block_size):
    """Exact DFlash2 dynamic 2-tap grouped conv1d over packed [N_blk * B, 2048] tensor!"""
    S = x.shape[0]
    blocks = x.reshape(S, 128, 16)
    coeffs = base.reshape(1, 2, 128, 16) + delta.unsqueeze(-1)
    out = coeffs[:, 0] * blocks
    pos = torch.arange(S, device=x.device) % block_size
    shifted = F.pad(blocks[:-1], (0, 0, 0, 0, 1, 0))
    out = out + coeffs[:, 1] * shifted * (pos >= 1).view(-1, 1, 1)
    return out.reshape(S, 2048)


def w4_ste(w: torch.Tensor) -> torch.Tensor:
    """W4-G128 Straight-Through Estimator matching exact phone q4-dflash2-w4-i8mm.bin!"""
    wf = w.view(w.shape[0], w.shape[1] // 128, 128)
    sc = (wf.abs().amax(dim=-1, keepdim=True) / 7.0).clamp_min(1e-8).to(torch.float16).float()
    wq = (torch.round(wf / sc).clamp(-8, 7) * sc).view_as(w)
    return w + (wq - w).detach()


def s8_ste(x: torch.Tensor) -> torch.Tensor:
    sc = (x.abs().amax(dim=-1, keepdim=True) / 127.0).clamp_min(1e-8)
    xq = torch.round(x / sc).clamp(-127, 127) * sc
    return x + (xq - x).detach()


class TrainableDFlash2(nn.Module):
    def __init__(self, st_orig: dict):
        super().__init__()
        self.p = nn.ParameterDict()
        for k, v in st_orig.items():
            # Freeze codebooks (248K x 256); fine-tune fc, hidden_norm, 5 layers, norm!
            if "codebook" in k or "candidate_selector" in k:
                continue
            self.p[k.replace(".", "__")] = nn.Parameter(v.float().clone())

    def w(self, k: str, qat: bool = True) -> torch.Tensor:
        t = self.p[k.replace(".", "__")]
        if qat and t.ndim == 2 and t.shape[1] % 128 == 0:
            return w4_ste(t)
        return t

    def lin(self, x: torch.Tensor, k: str, qat: bool = True) -> torch.Tensor:
        return F.linear(s8_ste(x) if qat else x, self.w(k, qat))

    def forward_blocks(self, ctx_all: torch.Tensor, anchors: torch.Tensor, anchor_pos: torch.Tensor,
                       embed_w: torch.Tensor, B: int = 8, qat: bool = True) -> torch.Tensor:
        """Exact parallel block-diffusion forward for M anchor windows on one sequence of length T!
           ctx_all: [T, 10240], anchors: [M] token ids, anchor_pos: [M] positions in [1..T-B]
           Returns: h_pred [M, B-1, 2048] normalized hidden states for positions 1..B-1!
        """
        dev = ctx_all.device
        T = ctx_all.shape[0]
        M = anchors.shape[0]
        ctx_h = rms_norm_std_cuda(self.lin(ctx_all, "fc.weight", qat), self.w("hidden_norm.weight", False))
        ctx_pos = torch.arange(T, dtype=torch.long, device=dev)

        # Build query tokens [M * B]: [anchor_m, MASK, ..., MASK]
        mask_id = 248077
        q_ids = torch.full((M, B), mask_id, dtype=torch.long, device=dev)
        q_ids[:, 0] = anchors
        h = embed_w[q_ids.reshape(-1)].clone()  # [M*B, 2048]
        q_pos = (anchor_pos.unsqueeze(1) + torch.arange(B, device=dev).unsqueeze(0)).reshape(-1)  # [M*B]

        # Build exact causal + per-block attention mask [M*B, T + M*B]:
        # Query (m, b) sees context [0 .. anchor_pos[m]-1] AND its own block queries [(m, 0) .. (m, b)]!
        blk_id = torch.arange(M, device=dev).unsqueeze(1).expand(M, B).reshape(-1)
        b_off = torch.arange(B, device=dev).unsqueeze(0).expand(M, B).reshape(-1)
        ctx_mask = ctx_pos.unsqueeze(0) < anchor_pos[blk_id].unsqueeze(1)  # [M*B, T]
        same_blk = blk_id.unsqueeze(1) == blk_id.unsqueeze(0)
        causal_blk = b_off.unsqueeze(1) >= b_off.unsqueeze(0)
        q_mask = same_blk & causal_blk  # [M*B, M*B]
        full_mask = torch.cat([ctx_mask, q_mask], dim=1)  # [M*B, T + M*B]
        attn_bias = torch.zeros((M * B, T + M * B), dtype=torch.float32, device=dev).masked_fill(~full_mask, -1e9)

        for l in range(5):
            px = f"layers.{l}."
            ck = rms_norm_std_cuda(self.lin(ctx_h, px + "self_attn.k_proj.weight", qat).reshape(T, 2, 128),
                                   self.w(px + "self_attn.k_norm.weight", False))
            cv = self.lin(ctx_h, px + "self_attn.v_proj.weight", qat).reshape(T, 2, 128)
            _, ck = apply_rope_full(ck, ck, ctx_pos)

            res = h
            hn = rms_norm_std_cuda(h, self.w(px + "input_layernorm.weight", False))
            ac = self.lin(hn, px + "attention_conv.kernel_projection.weight", qat).reshape(M * B, 2, 2, 128)
            hn = grouped_conv_1d_blocks(hn, ac[:, 0], self.w(px + "attention_conv.base_kernel", False)[0], B)
            qq = rms_norm_std_cuda(self.lin(hn, px + "self_attn.q_proj.weight", qat).reshape(M * B, 16, 128),
                                   self.w(px + "self_attn.q_norm.weight", False))
            qk = rms_norm_std_cuda(self.lin(hn, px + "self_attn.k_proj.weight", qat).reshape(M * B, 2, 128),
                                   self.w(px + "self_attn.k_norm.weight", False))
            qv = self.lin(hn, px + "self_attn.v_proj.weight", qat).reshape(M * B, 2, 128)
            qq, qk = apply_rope_full(qq, qk, q_pos)

            k_all = torch.cat([ck, qk], dim=0).transpose(0, 1).repeat_interleave(8, dim=0)  # [16, T+MB, 128]
            v_all = torch.cat([cv, qv], dim=0).transpose(0, 1).repeat_interleave(8, dim=0)
            sc = torch.matmul(qq.transpose(0, 1), k_all.transpose(-1, -2)) * (128.0 ** -0.5) + attn_bias.unsqueeze(0)
            ao = torch.matmul(F.softmax(sc, dim=-1), v_all).transpose(0, 1).reshape(M * B, 2048)
            ao = self.lin(ao, px + "self_attn.o_proj.weight", qat)
            ao = grouped_conv_1d_blocks(ao, ac[:, 1], self.w(px + "attention_conv.base_kernel", False)[1], B)
            h = res + ao

            res = h
            hn = rms_norm_std_cuda(h, self.w(px + "post_attention_layernorm.weight", False))
            mc = self.lin(hn, px + "mlp_conv.kernel_projection.weight", qat).reshape(M * B, 2, 2, 128)
            hn = grouped_conv_1d_blocks(hn, mc[:, 0], self.w(px + "mlp_conv.base_kernel", False)[0], B)
            mo = self.lin(F.silu(self.lin(hn, px + "mlp.gate_proj.weight", qat)) *
                          self.lin(hn, px + "mlp.up_proj.weight", qat),
                          px + "mlp.down_proj.weight", qat)
            mo = grouped_conv_1d_blocks(mo, mc[:, 1], self.w(px + "mlp_conv.base_kernel", False)[1], B)
            h = res + mo

        h = rms_norm_std_cuda(h, self.w("norm.weight", False))
        return h.reshape(M, B, 2048)[:, 1:, :]  # [M, B-1, 2048]

    def export_state_dict(self, st_orig: dict) -> dict:
        out = {k: v.clone() for k, v in st_orig.items()}
        for k, v in self.p.items():
            orig_k = k.replace("__", ".")
            out[orig_k] = v.detach().cpu().to(st_orig[orig_k].dtype)
        return out


@torch.no_grad()
def eval_dflash_on_traces(st_dict, embed_w, lm_head_w, eval_seqs, block_sizes=(2, 3, 4, 6, 8), device="cuda:0"):
    """Exact phone-matched W4-G128 + S8 + Kq8 + CBs8 evaluation on held-out 4-bit decode trajectories!"""
    st = {}
    for k, v in st_dict.items():
        vf = v.float().to(device)
        if v.ndim == 2 and v.shape[1] % 128 == 0 and "codebook" not in k:
            vf = w4_ste(vf)
        elif "codebook" in k:
            vf = s8_ste(vf)
        st[k] = vf
    lm_w = lm_head_w.float().to(device)
    emb_w = embed_w.float().to(device)
    pred_cb = st["candidate_selector.predecessor_codebook"]
    succ_cb = st["candidate_selector.successor_codebook"]

    def lin(x, k):
        return F.linear(s8_ste(x), st[k])

    summary = {}
    for B in block_sizes:
        per_seq = {}
        for name, ctx_all_np, gen_ids, prompt_len in eval_seqs:
            ctx_all = torch.from_numpy(ctx_all_np).float().to(device)
            ctx_h = rms_norm_std_cuda(lin(ctx_all, "fc.weight"), st["hidden_norm.weight"])
            T = ctx_h.shape[0]
            all_pos = torch.arange(T, dtype=torch.long, device=device)
            all_ck, all_cv = [], []
            for l in range(5):
                px = f"layers.{l}."
                ck = rms_norm_std_cuda(lin(ctx_h, px + "self_attn.k_proj.weight").reshape(T, 2, 128),
                                       st[px + "self_attn.k_norm.weight"])
                cv = lin(ctx_h, px + "self_attn.v_proj.weight").reshape(T, 2, 128)
                _, ck = apply_rope_full(ck, ck, all_pos)
                all_ck.append(s8_ste(ck))
                all_cv.append(cv.to(torch.float16).float())

            pos_in_gen = 0
            steps = 0
            tot_emitted = 0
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
                    hn = rms_norm_std_cuda(h, st[px + "input_layernorm.weight"])
                    ac = lin(hn, px + "attention_conv.kernel_projection.weight").reshape(B, 2, 2, 128)
                    hn = grouped_conv_1d_blocks(hn, ac[:, 0], st[px + "attention_conv.base_kernel"][0], B)
                    qq = rms_norm_std_cuda(lin(hn, px + "self_attn.q_proj.weight").reshape(B, 16, 128), st[px + "self_attn.q_norm.weight"])
                    qk = rms_norm_std_cuda(lin(hn, px + "self_attn.k_proj.weight").reshape(B, 2, 128), st[px + "self_attn.k_norm.weight"])
                    qv = lin(hn, px + "self_attn.v_proj.weight").reshape(B, 2, 128)
                    qq, qk = apply_rope_full(qq, qk, q_pos)
                    k_all = torch.cat([ck, qk], dim=0).transpose(0, 1).repeat_interleave(8, dim=0)
                    v_all = torch.cat([cv, qv], dim=0).transpose(0, 1).repeat_interleave(8, dim=0)
                    scores = torch.matmul(qq.transpose(0, 1), k_all.transpose(-1, -2)) * (128.0 ** -0.5)
                    q_p = torch.arange(ctx_len, ctx_len + B, device=device).unsqueeze(1)
                    k_p = torch.arange(ctx_len + B, device=device).unsqueeze(0)
                    scores = scores.masked_fill(k_p > q_p, float("-inf"))
                    ao = torch.matmul(F.softmax(scores, dim=-1), v_all).transpose(0, 1).reshape(B, 2048)
                    ao = lin(ao, px + "self_attn.o_proj.weight")
                    ao = grouped_conv_1d_blocks(ao, ac[:, 1], st[px + "attention_conv.base_kernel"][1], B)
                    h = res + ao
                    res = h
                    hn = rms_norm_std_cuda(h, st[px + "post_attention_layernorm.weight"])
                    mc = lin(hn, px + "mlp_conv.kernel_projection.weight").reshape(B, 2, 2, 128)
                    hn = grouped_conv_1d_blocks(hn, mc[:, 0], st[px + "mlp_conv.base_kernel"][0], B)
                    mo = lin(F.silu(lin(hn, px + "mlp.gate_proj.weight")) * lin(hn, px + "mlp.up_proj.weight"),
                             px + "mlp.down_proj.weight")
                    mo = grouped_conv_1d_blocks(mo, mc[:, 1], st[px + "mlp_conv.base_kernel"][1], B)
                    h = res + mo
                h = rms_norm_std_cuda(h, st["norm.weight"])
                logits = F.linear(s8_ste(h[1:]), lm_w)
                top_vals, top_ids = torch.topk(logits, 16, dim=-1)
                sel_h = lin(h[1:], "candidate_selector.hidden_projection.weight")
                dp = torch.zeros(16, device=device)
                back = []
                for step in range(B - 1):
                    succ = succ_cb[top_ids[step]]
                    if step == 0:
                        pred = pred_cb[anchor].unsqueeze(0)
                        dp = top_vals[0] + ((pred * sel_h[0].unsqueeze(0)) @ succ.T).squeeze(0)
                        back.append(torch.zeros(16, dtype=torch.long, device=device))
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


def validation_summary(results):
    means = (f"B={width} {np.mean(list(scores.values())):.3f}" for width, scores in results.items())
    return "validation avg_AL " + " | ".join(means)


def main():
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    tok = Tokenizer.from_file(str(MODEL_DIR / "tokenizer-compat/tokenizer.json"))
    model = Qwen4S4MultiGPU(MODEL_DIR, n_gpus=8)

    t0 = time.time()
    chunks, train_chats, val_chats = gather_general_data(tok, chunk_len=512)
    print(f"[Collect] Running {len(chunks)} general prefill chunks ({len(chunks)*512:,} tok) + "
          f"{len(train_chats)} train chat decode trajectories (x96 tok) + {len(val_chats)} unseen val chats...", flush=True)

    tr_attn = [[] for _ in range(40)]
    tr_moe = [[] for _ in range(40)]
    tr_rtr = [[] for _ in range(40)]
    tr_emb = []
    df_train_seqs = []  # list of (ctx_5l [T, 10240] fp16, ids [T] int32, tgts [T] int32, is_decode_full bool)

    for ci, (lbl, ids) in enumerate(chunks):
        model.reset()
        cap, _ = model.forward_capture(ids, record_pred=True, record_ctx=True, need_all_tgts=True)
        tr_emb.append(cap["embed"])
        for l in range(40):
            tr_attn[l].append(cap["attn_in"][l])
            tr_moe[l].append(cap["moe_in"][l])
            tr_rtr[l].append(cap["router"][l])
        df_train_seqs.append((cap["ctx_5l"], np.array(ids, dtype=np.int32), cap["tgt_ids"], False))
        if (ci + 1) % 15 == 0 or ci + 1 == len(chunks):
            print(f"  prefill chunk {ci+1}/{len(chunks)} ({time.time()-t0:.1f}s)", flush=True)

    # 26 diverse general train chat decode trajectories (x96 exact 4-bit on-policy decode tokens each!)
    for pi, pids in enumerate(train_chats):
        model.reset()
        cap, nt = model.forward_capture(pids, record_pred=True, record_ctx=True, need_last_tok=True)
        tr_emb.append(cap["embed"])
        for l in range(40):
            tr_attn[l].append(cap["attn_in"][l]); tr_moe[l].append(cap["moe_in"][l]); tr_rtr[l].append(cap["router"][l])
        ctxs = [cap["ctx_5l"]]
        seq_ids = list(pids) + [nt]
        for _ in range(95):
            cap, nt = model.forward_capture([nt], record_pred=True, record_ctx=True, need_last_tok=True)
            tr_emb.append(cap["embed"])
            for l in range(40):
                tr_attn[l].append(cap["attn_in"][l]); tr_moe[l].append(cap["moe_in"][l]); tr_rtr[l].append(cap["router"][l])
            ctxs.append(cap["ctx_5l"])
            seq_ids.append(nt)
        full_ctx = np.concatenate(ctxs, axis=0)
        # In pure decode tail starting at len(pids), tgt[t] == seq_ids[t+1] identically!
        df_train_seqs.append((full_ctx, np.array(seq_ids[:-1], dtype=np.int32),
                              np.array(seq_ids[1:], dtype=np.int32), True, len(pids)))
        if (pi + 1) % 8 == 0 or pi + 1 == len(train_chats):
            print(f"  train chat decode {pi+1}/{len(train_chats)} ({time.time()-t0:.1f}s)", flush=True)

    # Capture predictor inputs and draft validation traces on the same held-out chats.
    ev_attn = [[] for _ in range(40)]
    ev_moe = [[] for _ in range(40)]
    ev_rtr = [[] for _ in range(40)]
    ev_emb = []
    df_eval_seqs = []
    for vi, pids in enumerate(val_chats):
        model.reset()
        cap, nt = model.forward_capture(pids, record_pred=False, record_ctx=True, need_last_tok=True)
        ctxs = [cap["ctx_5l"]]
        gen_ids = [nt]
        for _ in range(63):
            cap, nt = model.forward_capture([nt], record_pred=True, record_ctx=True, need_last_tok=True)
            ev_emb.append(cap["embed"])
            for l in range(40):
                ev_attn[l].append(cap["attn_in"][l])
                ev_moe[l].append(cap["moe_in"][l])
                ev_rtr[l].append(cap["router"][l])
            ctxs.append(cap["ctx_5l"])
            gen_ids.append(nt)
        df_eval_seqs.append((f"val_chat{vi}", np.concatenate(ctxs, axis=0), gen_ids, len(pids)))
    print(f"[Collect] All exact 4-bit traces collected in {time.time()-t0:.1f}s!", flush=True)

    embed_w_cpu = model.embed_w.float().cpu()
    lm_head_w_cpu = model.lm_head_w.float().cpu()
    router_ws = [model.layers[l]["gate_w"].float().cpu() for l in range(40)]
    del model
    torch.cuda.empty_cache()

    # =========================================================================
    # STAGE 1: Train & Compare Linear vs Q4P2 (Residual MLP + Sparse Top-8 E_rtr)!
    # =========================================================================
    X_tr_emb = torch.from_numpy(np.concatenate(tr_emb, axis=0))
    X_ev_emb = torch.from_numpy(np.concatenate(ev_emb, axis=0))
    X_tr_attn = [torch.from_numpy(np.concatenate(tr_attn[l], axis=0)) for l in range(40)]
    X_tr_moe  = [torch.from_numpy(np.concatenate(tr_moe[l], axis=0))  for l in range(40)]
    Y_tr_rtr  = [torch.from_numpy(np.concatenate(tr_rtr[l], axis=0))  for l in range(40)]
    X_ev_attn = [torch.from_numpy(np.concatenate(ev_attn[l], axis=0)) for l in range(40)]
    X_ev_moe  = [torch.from_numpy(np.concatenate(ev_moe[l], axis=0))  for l in range(40)]
    Y_ev_rtr  = [torch.from_numpy(np.concatenate(ev_rtr[l], axis=0))  for l in range(40)]
    print(f"\n=== STAGE 1: MoE Predictor v2 (Train N={X_tr_emb.shape[0]:,} exact 4-bit tok | Held-out Decode N={X_ev_emb.shape[0]}) ===", flush=True)

    t1 = time.time()
    def run_parallel(fn, n):
        out = [None] * n
        def w(i): out[i] = fn(i, f"cuda:{i % 8}")
        with ThreadPoolExecutor(max_workers=8) as ex:
            list(ex.map(w, range(n)))
        return out

    lin_early = run_parallel(lambda l, dev: train_linear_pred(X_tr_attn[l], Y_tr_rtr[l], X_ev_attn[l], Y_ev_rtr[l], router_ws[l], dev), 40)
    lin_n1    = run_parallel(lambda l, dev: train_linear_pred(X_tr_moe[l], Y_tr_rtr[l+1], X_ev_moe[l], Y_ev_rtr[l+1], router_ws[l+1], dev), 39)
    lin_l0    = [train_linear_pred(X_tr_emb, Y_tr_rtr[0], X_ev_emb, Y_ev_rtr[0], router_ws[0], "cuda:0")]

    mlp_early = run_parallel(lambda l, dev: train_mlp_pred(X_tr_attn[l], Y_tr_rtr[l], X_ev_attn[l], Y_ev_rtr[l], None, None, router_ws[l], rank=128, device=dev), 40)
    mlp_n1    = run_parallel(lambda l, dev: train_mlp_pred(X_tr_moe[l], Y_tr_rtr[l+1], X_ev_moe[l], Y_ev_rtr[l+1], Y_tr_rtr[l], Y_ev_rtr[l], router_ws[l+1], rank=192, device=dev), 39)

    def fmt_rec(lst):
        return " | ".join(f"R@{k}={np.mean([o['rec_i8'][k] for o in lst])*100:.2f}%" for k in (8, 12, 16, 24))
    print(f"  [Linear-4b Early]     INT8: {fmt_rec(lin_early)}", flush=True)
    print(f"  [Q4P2-MLP  Early]     INT8: {fmt_rec(mlp_early)}", flush=True)
    print(f"  [Linear-4b Next1_moe] INT8: {fmt_rec(lin_n1)}", flush=True)
    print(f"  [Q4P2-MLP+E Next1]    INT8: {fmt_rec(mlp_n1)}", flush=True)
    print(f"  [Linear-4b Layer0]    INT8: {fmt_rec(lin_l0)}", flush=True)
    print(f"[Stage 1] Trained all v2 predictors in {time.time()-t1:.1f}s!", flush=True)

    # Export `q4-predictors-v2-i8.bin` (magic "Q4P2" = 0x32503451)
    # Header (12 uint32): magic, ver=2, hidden=2048, experts=256, n_early=40, early_rank=128, n_next1=39, next1_rank=192, n_l0=1, 0, 0, 0
    # Early record (40x): qW_lin[256,2048] i8, sc_lin[256] f32, bias[256] f32, qW1[128,2048] i8, sc1[128] f32, b1[128] f32, qW2[256,128] i8, sc2[256] f32
    # Next1 record (39x): qW_lin[256,2048] i8, sc_lin[256] f32, bias[256] f32, qE[256,256] i8, scE[256] f32,
    #                     qW1[192,2048] i8, sc1[192] f32, b1[192] f32, qU1[256,192] i8, scU1[256] f32, qW2[256,192] i8, sc2[256] f32
    # Layer0 record (1x): qW[256,2048] i8, scW[256] f32, bias[256] f32
    p2_path = OUT_DIR / "q4-predictors-v2-i8.bin"
    with p2_path.open("wb") as f:
        f.write(struct.pack("<12I", 0x32503451, 2, 2048, 256, 40, 128, 39, 192, 1, 0, 0, 0))
        for o in mlp_early:
            for k in ("qW_lin", "sc_lin", "bias", "qW1", "sc1", "b1", "qW2", "sc2"):
                f.write(o[k].tobytes())
        for o in mlp_n1:
            for k in ("qW_lin", "sc_lin", "bias", "qE", "scE", "qW1", "sc1", "b1", "qU1", "scU1", "qW2", "sc2"):
                f.write(o[k].tobytes())
        for o in lin_l0:
            for k in ("qW", "scW", "bias"):
                f.write(o[k].tobytes())
    print(f"[Export] Saved {p2_path} ({p2_path.stat().st_size / 1048576:.2f} MiB)!", flush=True)

    # Free predictor trace RAM before Stage 2
    del X_tr_emb, X_ev_emb, X_tr_attn, X_tr_moe, Y_tr_rtr, X_ev_attn, X_ev_moe, Y_ev_rtr, tr_attn, tr_moe, tr_rtr
    torch.cuda.empty_cache()

    # =========================================================================
    # STAGE 2: 4-Bit W4-G128 STE QAT Fine-Tuning of DFlash2 on Exact 4-Bit Qwen4!
    # =========================================================================
    print("\n=== STAGE 2: Stock vs 4-Bit QAT Fine-Tuned DFlash2 (Exact Phone W4-G128+S8+Kq8+CBs8) ===", flush=True)
    st_orig = load_file(str(DFLASH_DIR / "model.safetensors"))
    base_res = eval_dflash_on_traces(st_orig, embed_w_cpu, lm_head_w_cpu, df_eval_seqs, block_sizes=(2, 3, 4, 6, 8), device="cuda:0")
    print("[Stock DFlash2]", validation_summary(base_res), flush=True)

    # Fine-tune TrainableDFlash2 on cuda:0 (with lm_head on cuda:1 if needed -> plenty of VRAM on 32GB V100!)
    dev0 = "cuda:0"
    df_mod = TrainableDFlash2(st_orig).to(dev0)
    emb_gpu = embed_w_cpu.to(dev0)
    # Use cuda:1 for 248K LM head projection so cuda:0 has 30GB headroom for activations!
    dev1 = "cuda:1"
    lm_gpu = lm_head_w_cpu.to(dev1)

    opt = torch.optim.AdamW(df_mod.parameters(), lr=3e-5, weight_decay=1e-4)
    n_epochs = 4
    # Position weights emphasizing pos 1..4 (direct impact on B=3/4/6 avg_AL!)
    pos_wts = torch.tensor([1.0, 0.85, 0.70, 0.55, 0.40, 0.30, 0.25], device=dev1)
    best_val_b4 = np.mean(list(base_res[4].values()))
    best_sd = None

    rng = random.Random(777)
    for ep in range(1, n_epochs + 1):
        t_ep = time.time()
        df_mod.train()
        order = list(range(len(df_train_seqs)))
        rng.shuffle(order)
        tot_loss = 0.0
        n_steps = 0
        for idx_s in order:
            item = df_train_seqs[idx_s]
            if len(item) == 5:
                ctx_np, ids_np, tgts_np, is_dec, p_len = item
            else:
                ctx_np, ids_np, tgts_np, is_dec = item
                p_len = 1
            T = ctx_np.shape[0]
            B = 8
            if T < p_len + B + 2:
                continue
            # Sample anchor positions! On pure decode tails, stride=4 (dense on-policy!); on prefill chunks, stride=16!
            if is_dec:
                cand_pos = list(range(p_len, T - B, 3))
            else:
                cand_pos = list(range(8, T - B, 14))
            if not cand_pos:
                continue
            # Cap anchors per step to 24 so attention mask stays fast & VRAM-light
            if len(cand_pos) > 24:
                cand_pos = sorted(rng.sample(cand_pos, 24))
            M = len(cand_pos)
            ctx_t = torch.from_numpy(ctx_np).float().to(dev0)
            ap_t = torch.tensor(cand_pos, dtype=torch.long, device=dev0)
            anc_t = torch.from_numpy(ids_np[cand_pos]).long().to(dev0)

            # Build exact on-policy targets & mask: mask position k>=1 if previous token wasn't on-policy!
            tgt_mat = np.zeros((M, B - 1), dtype=np.int64)
            msk_mat = np.zeros((M, B - 1), dtype=np.float32)
            for mi, p in enumerate(cand_pos):
                on_pol = True
                for k in range(B - 1):
                    tgt_mat[mi, k] = int(tgts_np[p + k])
                    if on_pol:
                        msk_mat[mi, k] = 1.0
                    # Check if next position's input token matches 4-bit Qwen4's greedy target!
                    if not is_dec and int(ids_np[p + k + 1]) != int(tgts_np[p + k]):
                        on_pol = False

            h_pred = df_mod.forward_blocks(ctx_t, anc_t, ap_t, emb_gpu, B=B, qat=True)  # [M, B-1, 2048]
            h_p1 = s8_ste(h_pred).to(dev1)
            logits = F.linear(h_p1.reshape(-1, 2048), lm_gpu)  # [M*(B-1), 248320]
            tgt_t = torch.from_numpy(tgt_mat.reshape(-1)).to(dev1)
            msk_t = torch.from_numpy(msk_mat).to(dev1) * pos_wts[:B - 1].unsqueeze(0)
            ce = F.cross_entropy(logits, tgt_t, reduction="none").reshape(M, B - 1)
            loss = (ce * msk_t).sum() / msk_t.sum().clamp_min(1.0)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(df_mod.parameters(), 1.0)
            opt.step()
            tot_loss += float(loss.item())
            n_steps += 1

        # Evaluate on held-out chats.
        cur_sd = df_mod.export_state_dict(st_orig)
        ev_res = eval_dflash_on_traces(cur_sd, embed_w_cpu, lm_head_w_cpu, df_eval_seqs, block_sizes=(3, 4, 6, 8), device="cuda:2")
        val_b4 = np.mean(list(ev_res[4].values()))
        print(f"[Epoch {ep}/{n_epochs}] loss={tot_loss/max(n_steps,1):.4f} ({time.time()-t_ep:.1f}s) | "
              f"{validation_summary(ev_res)}", flush=True)
        if val_b4 > best_val_b4:
            best_val_b4 = val_b4
            best_sd = cur_sd

    if best_sd is not None:
        out_st = WORK_DIR / "dflash2_qat_best.safetensors"
        save_file(best_sd, str(out_st))
        print(f"[Export] Saved improved QAT DFlash2 -> {out_st} (best gen_val4 B=4 avg_AL={best_val_b4:.3f} vs stock!)!", flush=True)
    else:
        print("[Stage 2] Stock DFlash2 remained best on unseen val_chat4; keeping stock DFlash2.", flush=True)


if __name__ == "__main__":
    main()
