# SPDX-License-Identifier: Apache-2.0
"""Shared S4-G128 quantization and Kirin NZ packing for Qwen4 weights."""

import numpy as np


def quantize_mse_s4_g128(w_nk: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """MSE-optimal symmetric S4 G128 quantization.
    Args:
        w_nk: float32 array [N, K], K % 128 == 0
    Returns:
        q_nk: int8 [N, K] in [-8, 7]
        sc_gn: float16 [K//128, N]
    """
    n, k = w_nk.shape
    g = k // 128
    wf = w_nk.reshape(n * g, 128)
    amax = np.maximum(np.max(np.abs(wf), axis=-1, keepdims=True), 1e-8)
    best_err = np.full((n * g,), np.inf, dtype=np.float32)
    best_sc = (amax / 7.0).astype(np.float16)
    for alpha in (1.0, 0.92, 0.85, 0.78, 0.72, 0.66):
        sc_f16 = np.maximum((amax * alpha / 7.0), 1e-7).astype(np.float16)
        sc_f32 = sc_f16.astype(np.float32)
        q = np.clip(np.rint(wf / sc_f32), -8.0, 7.0)
        diff = wf - q * sc_f32
        err = np.einsum("ij,ij->i", diff, diff)
        m = err < best_err
        best_err[m] = err[m]
        best_sc[m] = sc_f16[m]
    sc_f32 = best_sc.astype(np.float32)
    q_nk = np.clip(np.rint(wf / sc_f32), -8.0, 7.0).astype(np.int8).reshape(n, k)
    sc_gn = np.ascontiguousarray(best_sc.reshape(n, g).T)
    return q_nk, sc_gn


def pack_s4_nz(w_nk: np.ndarray) -> np.ndarray:
    n, k = w_nk.shape
    reordered = (
        w_nk.reshape(n // 128, 8, 16, k // 64, 64)
        .transpose(0, 3, 1, 2, 4)
        .reshape(-1)
    )
    lo = reordered[0::2].astype(np.uint8) & np.uint8(0x0F)
    hi = (reordered[1::2].astype(np.uint8) & np.uint8(0x0F)) << 4
    return np.ascontiguousarray(lo | hi)


def pack_fp16_scales(sc_gn: np.ndarray) -> np.ndarray:
    g, n = sc_gn.shape
    return np.ascontiguousarray(sc_gn.T.reshape(n // 128, 128, g).transpose(0, 2, 1))
