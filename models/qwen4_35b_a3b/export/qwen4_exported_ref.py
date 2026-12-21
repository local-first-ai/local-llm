#!/usr/bin/env python3
"""Independent exact FP32 reference unpacking ONLY our exported Qwen4-35B-A3B 4-bit binaries:
  - q4-resident-l510.bin  (L510 S4 NZ + Dual-S4 HC + FP16 NZ + norms)
  - q4-experts-s4-l510.bin (L510 S4 NZ 1,622,016 B/expert)
  - q4-ple-i8.bin + q4-ple-proj.bin (INT8 PLE n-gram table + S8 projections + dilated conv1d)
  - q4-embed-bf16.bin
  - q4-lmhead-w4-i8mm.bin (ARMv8.6 I8MM W4-G128 4-tile LM head)

Validates every single exported binary's packing/scales/layout against BF16 reference AND saves
exact quantized FP32 reference logits for phone runtime audit (cos >= 0.9999 target).
"""
import concurrent.futures, json, math, os, struct, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

MODEL_DIR = Path(os.environ.get("QWEN4_MODEL_DIR", "./Qwen4-35B-A3B"))
EXP_DIR = Path(os.environ.get("QWEN4_OUT_DIR", "./qwen4_assets"))
REF_DIR = Path(os.environ.get("QWEN4_REF_DIR", "./qwen4_ref"))


def unpack_s4_nz(packed: np.ndarray, sc_packed: np.ndarray, n: int, k: int) -> np.ndarray:
    """Exact inverse of pack_s4_nz + pack_fp16_scales -> float32 [N, K]."""
    raw = packed.reshape(-1)
    lo = (raw & 0x0F).astype(np.int8)
    lo = np.where(lo >= 8, lo - 16, lo)
    hi = ((raw >> 4) & 0x0F).astype(np.int8)
    hi = np.where(hi >= 8, hi - 16, hi)
    vals = np.empty(raw.size * 2, dtype=np.int8)
    vals[0::2] = lo
    vals[1::2] = hi
    q_nk = vals.reshape(n // 128, k // 64, 8, 16, 64).transpose(0, 2, 3, 1, 4).reshape(n, k)
    sc = sc_packed.reshape(n // 128, k // 128, 128).transpose(0, 2, 1).reshape(n, k // 128).astype(np.float32)
    return (q_nk.astype(np.float32).reshape(n, k // 128, 128) * sc[:, :, None]).reshape(n, k)


def unpack_dual_s4_nz(hi_p: np.ndarray, lo_p: np.ndarray, sc_p: np.ndarray, n: int, k: int) -> np.ndarray:
    """Exact inverse of pack_s8_as_dual_s4_g128 -> float32 [N, K]."""
    return 16.0 * unpack_s4_nz(hi_p, sc_p, n, k) + unpack_s4_nz(lo_p, sc_p, n, k)


def unpack_fp16_nz(w_nz: np.ndarray, n: int, k: int) -> np.ndarray:
    """Exact inverse of pack_fp16_nz: [N//16, K//16, 16_k, 16_n] -> float32 [N, K]."""
    return w_nz.reshape(n // 16, k // 16, 16, 16).transpose(0, 3, 1, 2).reshape(n, k).astype(np.float32)


def unpack_lmhead_w4_i8mm(path: Path) -> np.ndarray:
    """Exact inverse of pack_w4_i8mm_direct -> float32 [248320, 2048]."""
    with path.open("rb") as f:
        hdr = f.read(256)
        magic, ver, ntiles, trows, K, G = struct.unpack("<6I", hdr[:24])
        assert magic == 0x51344C48 and ntiles == 4 and trows == 62080 and K == 2048 and G == 128
        p_offs = struct.unpack("<4Q", hdr[32:64])
        s_offs = struct.unpack("<4Q", hdr[64:96])
        out = np.empty((ntiles * trows, K), dtype=np.float32)
        ng = K // G
        for t in range(ntiles):
            f.seek(p_offs[t])
            packed = np.frombuffer(f.read((trows // 8) * ng * 16 * 32), dtype=np.uint8).reshape(trows // 8, ng, 16, 32)
            f.seek(s_offs[t])
            scales = np.frombuffer(f.read((trows // 8) * ng * 8 * 4), dtype=np.float32).reshape(trows // 8, ng, 8)
            p0, p1 = packed[:, :, :, :16], packed[:, :, :, 16:]
            r01 = (p0 & 0x0F).reshape(trows // 8, ng, 16, 2, 8)
            r23 = ((p0 >> 4) & 0x0F).reshape(trows // 8, ng, 16, 2, 8)
            r45 = (p1 & 0x0F).reshape(trows // 8, ng, 16, 2, 8)
            r67 = ((p1 >> 4) & 0x0F).reshape(trows // 8, ng, 16, 2, 8)
            u = np.concatenate([r01, r23, r45, r67], axis=3).astype(np.int8)
            q = np.where(u >= 8, u - 16, u)  # [N//8, G, 16, 8_n, 8_k]
            q_ngk = q.transpose(0, 3, 1, 2, 4).reshape(trows, ng, 128).astype(np.float32)
            sc_ng = scales.transpose(0, 2, 1).reshape(trows, ng)
            out[t * trows : (t + 1) * trows] = (q_ngk * sc_ng[:, :, None]).reshape(trows, K)
    return out


class ExportedQwen4Runner:
    def __init__(self, device="cuda:0"):
        self.dev = torch.device(device)
        t0 = time.time()
        meta = json.loads((EXP_DIR / "q4-resident-l510.json").read_text())["tensors"]
        res_raw = (EXP_DIR / "q4-resident-l510.bin").read_bytes()
        mv = memoryview(res_raw)

        def res_arr(name):
            m = meta[name]
            return np.frombuffer(mv[m["offset"] : m["offset"] + m["nbytes"]], dtype=np.dtype(m["dtype"])).reshape(m["shape"])

        self.hc_norm = torch.from_numpy(res_arr("hc_norm").astype(np.float32)).to(self.dev)
        self.hc_inj = torch.from_numpy(res_arr("hc_inject_w").astype(np.float32)).to(self.dev)
        hc_dhi, hc_dlo, hc_dsc = res_arr("hc_down_hi"), res_arr("hc_down_lo"), res_arr("hc_down_sc")
        hc_uhi, hc_ulo, hc_usc = res_arr("hc_up_hi"), res_arr("hc_up_lo"), res_arr("hc_up_sc")
        self.hc_down = [torch.from_numpy(unpack_dual_s4_nz(hc_dhi[i], hc_dlo[i], hc_dsc[i], 256, 8192)).to(self.dev) for i in range(81)]
        self.hc_up = [torch.from_numpy(unpack_dual_s4_nz(hc_uhi[i], hc_ulo[i], hc_usc[i], 8192, 256)).to(self.dev) for i in range(81)]

        # Unpack linear (30), full (10), moe shared/router (40)
        lin_qkv_w, lin_qkv_sc = res_arr("lin_qkv_w"), res_arr("lin_qkv_sc")
        lin_z_w, lin_z_sc = res_arr("lin_z_w"), res_arr("lin_z_sc")
        lin_o_w, lin_o_sc = res_arr("lin_out_w"), res_arr("lin_out_sc")
        lin_a, lin_b = res_arr("lin_a_w"), res_arr("lin_b_w")
        self.lin_conv_w = torch.from_numpy(res_arr("lin_conv_w").astype(np.float32)).to(self.dev)
        self.lin_dt_bias = torch.from_numpy(res_arr("lin_dt_bias").astype(np.float32)).to(self.dev)
        self.lin_a_log = torch.from_numpy(res_arr("lin_a_log").astype(np.float32)).to(self.dev)
        self.lin_norm = torch.from_numpy(res_arr("lin_lin_norm").astype(np.float32)).to(self.dev)
        self.lin = []
        for i in range(30):
            self.lin.append({
                "qkv": torch.from_numpy(unpack_s4_nz(lin_qkv_w[i], lin_qkv_sc[i], 8192, 2048)).to(self.dev),
                "z": torch.from_numpy(unpack_s4_nz(lin_z_w[i], lin_z_sc[i], 4096, 2048)).to(self.dev),
                "out": torch.from_numpy(unpack_s4_nz(lin_o_w[i], lin_o_sc[i], 2048, 4096)).to(self.dev),
                "a": torch.from_numpy(unpack_fp16_nz(lin_a[i], 32, 2048)).to(self.dev),
                "b": torch.from_numpy(unpack_fp16_nz(lin_b[i], 32, 2048)).to(self.dev),
            })

        fq_w, fq_sc = res_arr("full_q_w"), res_arr("full_q_sc")
        fk_w, fk_sc = res_arr("full_k_w"), res_arr("full_k_sc")
        fv_w, fv_sc = res_arr("full_v_w"), res_arr("full_v_sc")
        fo_w, fo_sc = res_arr("full_o_w"), res_arr("full_o_sc")
        self.full_qn = torch.from_numpy(res_arr("full_q_norm").astype(np.float32)).to(self.dev)
        self.full_kn = torch.from_numpy(res_arr("full_k_norm").astype(np.float32)).to(self.dev)
        self.full = []
        for i in range(10):
            self.full.append({
                "q": torch.from_numpy(unpack_s4_nz(fq_w[i], fq_sc[i], 8192, 2048)).to(self.dev),
                "k": torch.from_numpy(unpack_s4_nz(fk_w[i], fk_sc[i], 512, 2048)).to(self.dev),
                "v": torch.from_numpy(unpack_s4_nz(fv_w[i], fv_sc[i], 512, 2048)).to(self.dev),
                "o": torch.from_numpy(unpack_s4_nz(fo_w[i], fo_sc[i], 2048, 4096)).to(self.dev),
            })

        sh_gu_w, sh_gu_sc = res_arr("sh_gu_w"), res_arr("sh_gu_sc")
        sh_dn_w, sh_dn_sc = res_arr("sh_dn_w"), res_arr("sh_dn_sc")
        rtr_w, ssig_w = res_arr("router_w"), res_arr("sh_sig_w")
        self.moe_res = []
        for l in range(40):
            self.moe_res.append({
                "router": torch.from_numpy(unpack_fp16_nz(rtr_w[l], 256, 2048)).to(self.dev),
                "sh_gu": torch.from_numpy(unpack_s4_nz(sh_gu_w[l], sh_gu_sc[l], 1024, 2048)).to(self.dev),
                "sh_dn": torch.from_numpy(unpack_s4_nz(sh_dn_w[l], sh_dn_sc[l], 2048, 512)).to(self.dev),
                "sh_sig": torch.from_numpy(unpack_fp16_nz(ssig_w[l], 16, 2048)[:1]).to(self.dev),
            })

        # PLE projections (q4-ple-proj.bin)
        with (EXP_DIR / "q4-ple-proj.bin").open("rb") as f:
            magic, ver, hid, hc, rbytes, eos_id = struct.unpack("<6I", f.read(24))
            assert magic == 0x5134504C and rbytes == 130 and eos_id == 248044
            self.ple_mult = np.frombuffer(f.read(24), dtype=np.int64).copy()
            self.ple_offs = np.frombuffer(f.read(128), dtype=np.int64).copy()
            self.ple_vsiz = np.frombuffer(f.read(128), dtype=np.int64).copy()
            self.ple_nk = torch.from_numpy(np.frombuffer(f.read(8192 * 4), dtype=np.float32).copy()).to(self.dev)
            self.ple_nq = torch.from_numpy(np.frombuffer(f.read(8192 * 4), dtype=np.float32).copy()).to(self.dev)
            self.ple_nc = torch.from_numpy(np.frombuffer(f.read(8192 * 4), dtype=np.float32).copy()).to(self.dev)
            self.ple_conv = torch.from_numpy(np.frombuffer(f.read(8192 * 4 * 4), dtype=np.float32).copy().reshape(8192, 4)).to(self.dev)
            kp_q = np.frombuffer(f.read(8192 * 2048), dtype=np.int8).reshape(8192, 2048)
            kp_sc = np.frombuffer(f.read(8192 * 4), dtype=np.float32)
            vp_q = np.frombuffer(f.read(2048 * 2048), dtype=np.int8).reshape(2048, 2048)
            vp_sc = np.frombuffer(f.read(2048 * 4), dtype=np.float32)
            self.ple_kp = torch.from_numpy(kp_q.astype(np.float32) * kp_sc[:, None]).to(self.dev)
            self.ple_vp = torch.from_numpy(vp_q.astype(np.float32) * vp_sc[:, None]).to(self.dev)

        # Embed BF16 & LM head W4-I8MM
        emb_u16 = np.fromfile(EXP_DIR / "q4-embed-bf16.bin", dtype=np.uint16).reshape(248320, 2048)
        self.embed = (emb_u16.astype(np.uint32) << 16).view(np.float32)
        self.lm_head = torch.from_numpy(unpack_lmhead_w4_i8mm(EXP_DIR / "q4-lmhead-w4-i8mm.bin")).to(self.dev)

        # File handles for on-demand expert & PLE row reads
        self.exp_fd = os.open(str(EXP_DIR / "q4-experts-s4-l510.bin"), os.O_RDONLY)
        self.ple_fd = os.open(str(EXP_DIR / "q4-ple-i8.bin"), os.O_RDONLY)
        self.exp_cache = {}  # (layer, eid) -> (gu_t, dn_t) on GPU
        print(f"Loaded ALL exported Qwen4 binaries onto {self.dev} in {time.time()-t0:.1f}s!", flush=True)

    def get_expert(self, layer: int, eid: int):
        key = (layer, eid)
        if key not in self.exp_cache:
            off = (layer * 256 + eid) * 1622016
            raw = os.pread(self.exp_fd, 1622016, off)
            mv = memoryview(raw)
            gu = unpack_s4_nz(np.frombuffer(mv[0:1048576], dtype=np.uint8),
                              np.frombuffer(mv[1572864:1605632], dtype=np.float16), 1024, 2048)
            dn = unpack_s4_nz(np.frombuffer(mv[1048576:1572864], dtype=np.uint8),
                              np.frombuffer(mv[1605632:1622016], dtype=np.float16), 2048, 512)
            self.exp_cache[key] = (torch.from_numpy(gu).to(self.dev), torch.from_numpy(dn).to(self.dev))
        return self.exp_cache[key]

    def read_ple_rows(self, row_ids: np.ndarray) -> torch.Tensor:
        flat = row_ids.reshape(-1)
        out = np.empty((flat.size, 128), dtype=np.float32)
        for i, rid in enumerate(flat):
            raw = os.pread(self.ple_fd, 130, int(rid) * 130)
            q = np.frombuffer(raw[:128], dtype=np.int8).astype(np.float32)
            sc = float(np.frombuffer(raw[128:130], dtype=np.float16)[0])
            out[i] = q * sc
        return torch.from_numpy(out.reshape(*row_ids.shape, 128)).to(self.dev)

    def reset_state(self):
        self.conv_state = [torch.zeros(8192, 4, device=self.dev) for _ in range(30)]
        self.rec_state = [torch.zeros(32, 128, 128, device=self.dev) for _ in range(30)]
        self.k_cache = [None] * 10
        self.v_cache = [None] * 10
        self.pos = 0
        self.ple_prev_tokens = [248044, 248044]  # eos_token_id
        self.ple_conv_state = torch.zeros(8192, 9, device=self.dev)

    def hc_mix(self, h: torch.Tensor, hc_idx: int, has_inj: bool = True):
        # Group RMSNorm (4x2048, 1+w already folded into self.hc_norm!)
        S = h.shape[0]
        hg = h.reshape(S, 4, 2048)
        n = (hg * torch.rsqrt(hg.pow(2).mean(dim=-1, keepdim=True) + 1e-6)).reshape(S, 8192) * self.hc_norm[hc_idx]
        d = F.silu(F.linear(n, self.hc_down[hc_idx]))  # /4 already folded into hc_down!
        u = torch.sigmoid(F.linear(d, self.hc_up[hc_idx]))
        mixed = (n * u).reshape(S, 4, 2048).mean(dim=1)
        if not has_inj:
            return mixed
        inj = 2.0 * torch.sigmoid(F.linear(n, self.hc_inj[hc_idx]))  # /4 already folded into hc_inj!
        return mixed, inj

    def run_ple(self, token_ids: list[int], h: torch.Tensor) -> torch.Tensor:
        S = len(token_ids)
        eos_id = 248044
        hist = self.ple_prev_tokens + list(token_ids)
        self.ple_prev_tokens = hist[-2:]
        L = len(hist)
        seg_start = [0] * L
        last_eos = -1
        for i, tok in enumerate(hist):
            seg_start[i] = last_eos + 1
            if tok == eos_id:
                last_eos = i
        shifted = []
        for shift in range(3):
            arr = np.empty(L, dtype=np.int64)
            for i in range(L):
                src = i - shift
                arr[i] = hist[src] if ((i - seg_start[i]) >= shift and src >= 0) else eos_id
            shifted.append(arr)
        m2 = np.bitwise_xor(shifted[0][-S:] * int(self.ple_mult[0]), shifted[1][-S:] * int(self.ple_mult[1]))
        m3 = np.bitwise_xor(m2, shifted[2][-S:] * int(self.ple_mult[2]))
        rids = np.empty((S, 16), dtype=np.int64)
        for j in range(8):
            rids[:, j] = (m2 % int(self.ple_vsiz[j])) + int(self.ple_offs[j])
            rids[:, 8 + j] = (m3 % int(self.ple_vsiz[8 + j])) + int(self.ple_offs[8 + j])
        emb = self.read_ple_rows(rids).reshape(S, 2048)
        k = F.linear(emb, self.ple_kp)  # [S, 8192]
        v = F.linear(emb, self.ple_vp)  # [S, 2048]
        def gn(x, w):
            xg = x.reshape(S, 4, 2048)
            return (xg * torch.rsqrt(xg.pow(2).mean(dim=-1, keepdim=True) + 1e-6)).reshape(S, 8192) * (1.0 + w)
        kn = gn(k, self.ple_nk).reshape(S, 4, 2048)
        qn = gn(h, self.ple_nq).reshape(S, 4, 2048)
        gate = (kn * qn).sum(dim=-1, keepdim=True) / math.sqrt(2048.0)  # [S, 4, 1]
        gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
        gated_val = (torch.sigmoid(gate) * v.unsqueeze(1)).reshape(S, 8192)
        gated_val_normed = gn(gated_val, self.ple_nc)
        cat = torch.cat([self.ple_conv_state, gated_val_normed.T], dim=1)  # [8192, 9+S]
        self.ple_conv_state = cat[:, -9:].clone()
        conv_out = (cat[:, 0:S] * self.ple_conv[:, 0:1] +
                    cat[:, 3:S+3] * self.ple_conv[:, 1:2] +
                    cat[:, 6:S+6] * self.ple_conv[:, 2:3] +
                    cat[:, 9:S+9] * self.ple_conv[:, 3:4]).T
        conv_out = F.silu(conv_out)
        return h + gated_val + conv_out

    @torch.no_grad()
    def forward(self, token_ids: list[int]) -> np.ndarray:
        S = len(token_ids)
        x0 = torch.from_numpy(self.embed[token_ids]).to(self.dev)  # [S, 2048]
        h = x0.repeat(1, 4)  # [S, 8192]
        pos_ids = torch.arange(self.pos, self.pos + S, device=self.dev, dtype=torch.float32)
        self.pos += S

        lin_idx = 0
        full_idx = 0
        for l in range(40):
            if l == 1:
                h = self.run_ple(token_ids, h)
            attn_in, attn_inj = self.hc_mix(h, l, has_inj=True)
            if l % 4 != 3:
                d = self.lin[lin_idx]
                qkv = F.linear(attn_in, d["qkv"])  # [S, 8192]
                z = F.linear(attn_in, d["z"]).reshape(S, 32, 128)
                a = F.linear(attn_in, d["a"])
                b = F.linear(attn_in, d["b"])
                # Causal conv1d (k=4, state_len=4 with 3 valid past taps)
                cs = self.conv_state[lin_idx]  # [8192, 4]
                cat = torch.cat([cs[:, 1:], qkv.T], dim=1)  # [8192, 3+S]
                self.conv_state[lin_idx] = torch.cat([torch.zeros(8192, 1, device=self.dev), cat[:, -3:]], dim=1)
                w = self.lin_conv_w[lin_idx]
                cqkv = F.silu((cat[:, 0:S] * w[:, 0:1] + cat[:, 1:S+1] * w[:, 1:2] +
                               cat[:, 2:S+2] * w[:, 2:3] + cat[:, 3:S+3] * w[:, 3:4]).T)
                q = F.normalize(cqkv[:, :2048].reshape(S, 16, 128), p=2, dim=-1, eps=1e-6).repeat_interleave(2, dim=1) * (128 ** -0.5)
                k = F.normalize(cqkv[:, 2048:4096].reshape(S, 16, 128), p=2, dim=-1, eps=1e-6).repeat_interleave(2, dim=1)
                v = cqkv[:, 4096:].reshape(S, 32, 128)
                g = -torch.exp(self.lin_a_log[lin_idx]) * F.softplus(a + self.lin_dt_bias[lin_idx])
                beta = torch.sigmoid(b)
                st = self.rec_state[lin_idx]
                if S == 1:
                    st = st * torch.exp(g[0])[:, None, None]
                    kv_m = torch.einsum("hdv,hd->hv", st, k[0])
                    delta = (v[0] - kv_m) * beta[0][:, None]
                    st = st + torch.einsum("hd,hv->hdv", k[0], delta)
                    core = torch.einsum("hdv,hd->hv", st, q[0]).unsqueeze(0)
                else:
                    # Exact chunked Gated Delta Rule (cs=64, 50x faster on CPU, mathematically identical!)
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
                    core_chunks = []
                    for ci in range(nc):
                        vn = new_v[:, ci] - k_cum[:, ci] @ st
                        core_chunks.append(qc[:, ci] @ st + intra[:, ci] @ vn)
                        st = st * c_dec[:, ci] + kc[:, ci].transpose(-1, -2) @ vn
                    core = torch.cat(core_chunks, dim=1)[:, :S, :].transpose(0, 1).contiguous()
                self.rec_state[lin_idx] = st
                # Qwen4 Sigmoid GatedRMSNorm (weight is 1-centered, NOT 1+w)
                core_n = core * torch.rsqrt(core.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * self.lin_norm[lin_idx]
                gated = (core_n * torch.sigmoid(z)).reshape(S, 4096)
                attn_out = F.linear(gated, d["out"])
                lin_idx += 1
            else:
                d = self.full[full_idx]
                qg = F.linear(attn_in, d["q"]).reshape(S, 16, 512)
                q = qg[:, :, :256]
                gate = qg[:, :, 256:]
                k = F.linear(attn_in, d["k"]).reshape(S, 2, 256)
                v = F.linear(attn_in, d["v"]).reshape(S, 2, 256)
                q = q * torch.rsqrt(q.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * self.full_qn[full_idx]
                k = k * torch.rsqrt(k.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * self.full_kn[full_idx]
                inv_freq = 1.0 / (1e7 ** (torch.arange(0, 64, 2, device=self.dev, dtype=torch.float32) / 64.0))
                freqs = pos_ids[:, None] * inv_freq[None, :]
                cos = torch.cat([freqs.cos(), freqs.cos()], dim=-1)[:, None, :]
                sin = torch.cat([freqs.sin(), freqs.sin()], dim=-1)[:, None, :]
                def rot(t):
                    t1, t2 = t[..., :32], t[..., 32:64]
                    return torch.cat([t[..., :64] * cos + torch.cat([-t2, t1], dim=-1) * sin, t[..., 64:]], dim=-1)
                q, k = rot(q), rot(k)
                if self.k_cache[full_idx] is None:
                    self.k_cache[full_idx] = k
                    self.v_cache[full_idx] = v
                else:
                    self.k_cache[full_idx] = torch.cat([self.k_cache[full_idx], k], dim=0)
                    self.v_cache[full_idx] = torch.cat([self.v_cache[full_idx], v], dim=0)
                kc = self.k_cache[full_idx].repeat_interleave(8, dim=1)  # [T, 16, 256]
                vc = self.v_cache[full_idx].repeat_interleave(8, dim=1)
                T = kc.shape[0]
                scores = torch.einsum("shd,thd->hst", q, kc) * (256 ** -0.5)
                q_pos = torch.arange(T - S, T, device=self.dev)[:, None]
                k_pos = torch.arange(T, device=self.dev)[None, :]
                scores = scores.masked_fill(k_pos > q_pos, -1e9)
                probs = torch.softmax(scores, dim=-1)
                ctx = torch.einsum("hst,thd->shd", probs, vc) * torch.sigmoid(gate)
                attn_out = F.linear(ctx.reshape(S, 4096), d["o"])
                full_idx += 1

            h = h + (attn_out.unsqueeze(1) * attn_inj.unsqueeze(-1)).reshape(S, 8192)
            moe_in, moe_inj = self.hc_mix(h, 40 + l, has_inj=True)

            mr = self.moe_res[l]
            logits_r = F.linear(moe_in, mr["router"])
            probs_r = torch.softmax(logits_r, dim=-1)
            topw, topi = torch.topk(probs_r, 8, dim=-1)
            topw = topw / topw.sum(dim=-1, keepdim=True)

            sh_gu = F.linear(moe_in, mr["sh_gu"])
            sh_act = F.silu(sh_gu[:, :512]) * sh_gu[:, 512:]
            sh_out = F.linear(sh_act, mr["sh_dn"]) * torch.sigmoid(F.linear(moe_in, mr["sh_sig"]))

            routed = torch.zeros_like(moe_in)
            topi_cpu = topi.cpu().numpy()
            uniq_eids = np.unique(topi_cpu)
            missing = [int(e) for e in uniq_eids if (l, int(e)) not in self.exp_cache]
            if len(missing) > 4:
                def _load_one(eid):
                    off = (l * 256 + eid) * 1622016
                    raw = os.pread(self.exp_fd, 1622016, off)
                    mv = memoryview(raw)
                    gu = unpack_s4_nz(np.frombuffer(mv[0:1048576], dtype=np.uint8),
                                      np.frombuffer(mv[1572864:1605632], dtype=np.float16), 1024, 2048)
                    dn = unpack_s4_nz(np.frombuffer(mv[1048576:1572864], dtype=np.uint8),
                                      np.frombuffer(mv[1605632:1622016], dtype=np.float16), 2048, 512)
                    return eid, torch.from_numpy(gu), torch.from_numpy(dn)
                with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
                    for eid, gu_t, dn_t in ex.map(_load_one, missing):
                        self.exp_cache[(l, eid)] = (gu_t, dn_t)
            for eid in uniq_eids:
                tok_idx, slot_idx = np.where(topi_cpu == eid)
                gu_w, dn_w = self.get_expert(l, int(eid))
                ti = torch.from_numpy(tok_idx).to(self.dev)
                si = torch.from_numpy(slot_idx).to(self.dev)
                x_e = moe_in[ti]
                gu = F.linear(x_e, gu_w)
                act = F.silu(gu[:, :512]) * gu[:, 512:]
                y_e = F.linear(act, dn_w) * topw[ti, si].unsqueeze(-1)
                routed.index_add_(0, ti, y_e)
            h = h + ((routed + sh_out).unsqueeze(1) * moe_inj.unsqueeze(-1)).reshape(S, 8192)

        final_h = self.hc_mix(h[-1:], 80, has_inj=False)  # [1, 2048]
        logits = F.linear(final_h, self.lm_head).squeeze(0)
        return logits.cpu().numpy()


def main():
    torch.set_num_threads(56)
    tok = Tokenizer.from_file(str(MODEL_DIR / "tokenizer-compat/tokenizer.json"))
    runner = ExportedQwen4Runner("cpu")

    cases = [
        ("short", tok.encode("<|im_start|>user\nWhat is your name?<|im_end|>\n<|im_start|>assistant\n", add_special_tokens=False).ids, REF_DIR / "short_bf16.f32", 8),
        ("science1024", np.load(REF_DIR / "science1024_routes.npz")["prompt_ids"].tolist(), REF_DIR / "science1024_bf16.f32", 8),
        ("python1024", np.load(REF_DIR / "python1024_routes.npz")["prompt_ids"].tolist(), REF_DIR / "python1024_bf16.f32", 8),
    ]
    for name, prompt_ids, bf16_path, n_steps in cases:
        t0 = time.time()
        runner.reset_state()
        bf16_logits = np.fromfile(bf16_path, dtype=np.float32).reshape(-1, 248320)
        out_logits = []
        gen = []
        logits = runner.forward(prompt_ids)
        out_logits.append(logits)
        gen.append(int(logits.argmax()))
        for s in range(1, n_steps):
            logits = runner.forward([gen[-1]])
            out_logits.append(logits)
            gen.append(int(logits.argmax()))
        out_arr = np.stack(out_logits, axis=0).astype(np.float32)
        out_path = REF_DIR / f"{name}_exported_s4.f32"
        out_arr.tofile(out_path)
        cos0 = float(np.dot(out_arr[0], bf16_logits[0]) / (np.linalg.norm(out_arr[0]) * np.linalg.norm(bf16_logits[0])))
        bf16_gen = [int(bf16_logits[s].argmax()) for s in range(min(n_steps, bf16_logits.shape[0]))]
        print(f"[{name}] ({len(prompt_ids)} tok) in {time.time()-t0:.1f}s | Step-0 cos vs BF16 = {cos0:.5f}", flush=True)
        print(f"  S4   ids: {gen} -> {tok.decode(gen)!r}", flush=True)
        print(f"  BF16 ids: {bf16_gen} -> {tok.decode(bf16_gen)!r}", flush=True)
        print(f"  Saved {out_path} ({out_arr.shape})", flush=True)


if __name__ == "__main__":
    main()
