#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Fit a pre-attention L+1 or post-routing L+2 prefetch table from q4-chat traces."""
import argparse
from pathlib import Path

import numpy as np


def read_traces(paths, preview=False):
    layers = 77 if preview else 39
    data = np.concatenate([np.fromfile(p, np.uint8).reshape(-1, layers, 1024, 8) for p in paths])
    if len(data) < 2:
        raise ValueError("Provide at least two 1024-token samples for train and validation")
    ordered = np.sort(data, axis=-1)
    if np.any(ordered[..., :-1] == ordered[..., 1:]):
        raise ValueError("Every token must have eight distinct expert IDs")
    return data


def indicators(data, layer):
    x = np.zeros((len(data) * 1024, 256), np.float32)
    np.put_along_axis(x, data[:, layer].reshape(-1, 8), 1, axis=1)
    return x


def fit(x, y):
    # Multi-output ridge regression with an unregularized bias.
    mx, my = x.mean(0), y.mean(0)
    xc = x - mx
    w = np.linalg.solve(xc.T @ xc + np.eye(256) * 80, xc.T @ (y - my))
    return np.vstack([my - mx @ w, w])


def hits(pred, actual):
    ids = np.argpartition(-pred, 8, axis=1)[:, :8]
    return np.take_along_axis(actual, ids, axis=1).sum(axis=1).mean()


def train(data, preview=False, refit=True):
    raw = bytearray(b"QN1E" if preview else b"QN2R")
    scores = []
    # Preview traces contain 39 exact layers followed by 38 pre-attention
    # estimates. Only the latter are available to the first prediction.
    for layer in range(38 if preview else 37):
        x = indicators(data, layer + 39 if preview else layer)
        y = indicators(data, layer + (1 if preview else 2))
        # Hold out the entire last sample, then refit on all calibration data.
        w = fit(x[:-1024], y[:-1024])
        pred = w[0] + x[-1024:] @ w[1:]
        prior = np.broadcast_to(y[:-1024].sum(0), pred.shape)
        scores.append((hits(pred, y[-1024:]), hits(prior, y[-1024:])))
        if refit:
            w = fit(x, y)
        raw.extend(w[0].astype("<f2").tobytes())
        raw.extend(np.rint(w[1:] * 512).clip(-127, 127).astype(np.int8).tobytes())
    return raw, np.mean(scores, axis=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preview", action="store_true",
                        help="train L+1 from --dump-preview traces instead of L+2 from --dump-route-ids")
    parser.add_argument("--hold-out-last", action="store_true",
                        help="exclude the last sample from the exported table for independent replay")
    parser.add_argument("traces", type=Path, nargs="+")
    parser.add_argument("-o", "--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.resolve() in (p.resolve() for p in args.traces):
        parser.error("Choose an output path distinct from the input traces")
    raw, (model, prior) = train(read_traces(args.traces, args.preview), args.preview, refit=not args.hold_out_last)
    args.output.write_bytes(raw)
    print(f"Held-out hits per eight before quantization {model:.3f}, frequency baseline {prior:.3f}")


if __name__ == "__main__":
    main()
