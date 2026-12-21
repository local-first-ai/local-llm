#!/usr/bin/env python3
"""Compare phone --dump-logits against exact 4-bit FP32 exported reference & BF16 reference."""
import os
import sys, numpy as np
from pathlib import Path
from tokenizers import Tokenizer

VOCAB = 248320
REF_DIR = Path(os.environ.get("QWEN4_REF_DIR", "./qwen4_ref"))
MODEL_DIR = Path(os.environ.get("QWEN4_MODEL_DIR", "./Qwen4-35B-A3B"))

def cos(a, b):
    a, b = a.astype(np.float64), b.astype(np.float64)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))

def main():
    if len(sys.argv) < 3:
        print("usage: check_phone_parity.py <prompt_name: short|science1024|python1024> <phone_logits.f32> [alt_ref.f32]")
        sys.exit(2)
    name = sys.argv[1]
    phone_p = Path(sys.argv[2])
    ref_p = Path(sys.argv[3]) if len(sys.argv) > 3 else (REF_DIR / f"{name}_exported_s4.f32")
    ref_s4 = np.fromfile(ref_p, dtype=np.float32).reshape(-1, VOCAB)
    phone = np.fromfile(phone_p, dtype=np.float32).reshape(-1, VOCAB)
    bf16_p = REF_DIR / f"{name}_bf16_logits.f32"
    ref_bf16 = np.fromfile(bf16_p, dtype=np.float32).reshape(-1, VOCAB) if bf16_p.exists() else None
    tok = Tokenizer.from_file(str(MODEL_DIR / "tokenizer-compat" / "tokenizer.json"))

    steps = min(len(ref_s4), len(phone))
    print(f"=== Phone Parity Audit [{name}] ({steps} steps, vocab={VOCAB}) ===")
    exact = 0
    for s in range(steps):
        c_s4 = cos(phone[s], ref_s4[s])
        tid_p = int(np.argmax(phone[s]))
        tid_r = int(np.argmax(ref_s4[s]))
        match = (tid_p == tid_r)
        if match:
            exact += 1
        extra = ""
        if ref_bf16 is not None and s < len(ref_bf16):
            extra = f" | cos_vs_BF16={cos(phone[s], ref_bf16[s]):.5f}"
        max_abs = float(np.max(np.abs(phone[s] - ref_s4[s])))
        print(f"  step {s}: cos_vs_S4={c_s4:.6f} max_abs={max_abs:.4f} | phone={tid_p}({tok.decode([tid_p])!r}) "
              f"ref={tid_r}({tok.decode([tid_r])!r}) {'OK' if match else 'DIFF'}{extra}")
    print(f"  Summary: exact_greedy={exact}/{steps}, min_cos_vs_S4={min(cos(phone[s], ref_s4[s]) for s in range(steps)):.6f}")

if __name__ == "__main__":
    main()
