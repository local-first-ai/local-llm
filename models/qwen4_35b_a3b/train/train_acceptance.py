# SPDX-License-Identifier: Apache-2.0
"""Fit Qwen4 draft survival and the phone's cost of checking each prefix."""
import argparse
from pathlib import Path

import numpy as np


def features(data):
    """Match AcceptanceController::Features. Last field is never an input."""
    ids, prob, _, gap, entropy, raw, label = np.moveaxis(data, -1, 0)
    valid = label >= 0
    size = valid.sum(-1, keepdims=True)
    j = np.broadcast_to(np.arange(ids.shape[-1]), ids.shape)
    prev = np.maximum(0, j - 1)
    nxt = np.minimum(ids.shape[-1] - 1, j + 1)
    low = np.minimum.accumulate(prob, axis=-1)
    mean = (prob * valid).sum(-1, keepdims=True) / np.maximum(1, size)
    fields = [
        prob, np.minimum(gap, 10) / 4, entropy / 3, np.clip(raw, 0, 10) / 4,
        np.where(j > 0, np.take_along_axis(prob, prev, -1), -1),
        np.where(j + 1 < size, np.take_along_axis(prob, nxt, -1), -1),
        np.where(j > 0, np.take_along_axis(low, prev, -1), 1),
        np.broadcast_to(mean, ids.shape), j / 4, j == 0, j == 1,
        np.broadcast_to(size / 5, ids.shape), ids < 256, ids < 2048, ids >= 16000,
        (j > 0) & (ids == np.take_along_axis(ids, prev, -1)),
        (j + 1 < size) & (ids == np.take_along_axis(ids, nxt, -1)),
    ]
    return np.stack(fields, axis=-1).astype(np.float32)


def load(path):
    with np.load(path, allow_pickle=False) as src:
        x = src['x'] if 'x' in src else features(src['data'])
        y = src['y'] if 'y' in src else src['data'][..., -1]
        t, chosen, names = src['timings'], src['chosen'], src['names']
    if (x.ndim != 4 or x.shape[-2:] != (5, 17) or y.shape != x.shape[:-1]
            or chosen.shape != y.shape[:-1] or t.shape != (*chosen.shape, 4)
            or not len(x) or names.shape != (len(x),) or len(set(names)) != len(names)
            or not np.isfinite(x).all() or not np.isfinite(t).all()
            or (t < 0).any() or not np.isin(t[..., 0], np.arange(7)).all()
            or not np.isin(chosen, np.arange(1, 7)).all()
            or (chosen > 1 + (y >= 0).sum(-1)).any()
            or not (y[..., 0] >= 0).any() or not np.isin(y, [-1, 0, 1, 2]).all()
            or (np.diff((y >= 0).astype(int), axis=-1) > 0).any()):
        raise ValueError('Malformed acceptance traces')
    return x, y.astype(np.int64), t, chosen, names


def fit_cost(timings):
    """Robust step costs. Calibrate only on the training partition."""
    b, reads, verify, draft = timings.reshape(-1, 4).T
    active = (b >= 1) & (b <= 6) & (verify > 0)
    b, reads, verify, draft = (v[active] for v in (b, reads, verify, draft))
    if not all((b == j).any() for j in range(2, 7)):
        raise ValueError('Need timings for every speculative width')
    widths = np.arange(2, 7)
    miss = np.array([np.median(reads[b == j]) for j in widths])
    latency = np.array([np.median(verify[b == j]) for j in widths])
    miss = np.maximum.accumulate(np.maximum(miss, 1))
    latency = np.maximum.accumulate(latency)
    kept = b >= 2
    idx = b[kept].astype(int) - 2
    dr = reads[kept] - miss[idx]
    dt = np.clip(verify[kept] - latency[idx], -40, 40)
    slope = np.clip(dr @ dt / max(dr @ dr, 1), 0, 1)
    return miss, latency, float(slope), float(np.median(draft[kept]))


def masks(y):
    correct = y == 0
    prefix = np.cumprod(correct, axis=-1).astype(bool)
    eligible = (y >= 0) & np.concatenate((np.ones_like(prefix[..., :1]), prefix[..., :-1]), -1)
    return prefix, eligible


def fit(train, valid):
    import torch
    import torch.nn.functional as F

    torch.manual_seed(562)
    torch.set_num_threads(1)
    net = torch.nn.Sequential(torch.nn.Linear(17, 24), torch.nn.ReLU(), torch.nn.Linear(24, 3))
    opt = torch.optim.AdamW(net.parameters(), lr=0.008)

    def partition(trace):
        x, y = trace[:2]
        prefix, eligible = masks(y)
        return tuple(torch.from_numpy(a.reshape(-1, 5, *a.shape[3:]))
                     for a in (x, y, prefix.astype(np.float32), eligible))

    x, y, prefix, eligible = partition(train)
    xv, yv, pv, ev = partition(valid)
    best = float('inf')
    for epoch in range(60):
        if epoch in (25, 45):
            opt.param_groups[0]['lr'] *= 0.3
        for ix in torch.randperm(len(x)).split(128):
            scores = net(x[ix])
            live = eligible[ix]
            observed = y[ix] >= 0
            prediction = scores.softmax(-1)[..., 0].cumprod(-1)
            loss = (F.cross_entropy(scores[live], y[ix][live])
                    + F.binary_cross_entropy(prediction[observed], prefix[ix][observed])
                    + (prediction[observed] - prefix[ix][observed]).square().mean())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        with torch.no_grad():
            pred = net(xv).softmax(-1)[..., 0].cumprod(-1)
            score = (pred[yv >= 0] - pv[yv >= 0]).square().mean().item()
            if score < best:
                weights = [v.detach().numpy().copy() for v in net.parameters()]
                best, selected = score, epoch + 1
    print(f'Validation selected epoch {selected} with prefix Brier score {best:.6f}')
    return weights


def probabilities(x, weights):
    w1, b1, w2, b2 = weights
    s = np.maximum(0, x @ w1.T + b1) @ w2.T + b2
    z = np.exp(s - s.max(-1, keepdims=True))
    return z[..., 0] / z.sum(-1)


def metrics(data, weights):
    x, y = data[:2]
    true, eligible = masks(y)
    valid = y >= 0
    for name, p in [('confidence', np.minimum(.995, .78 * x[..., 0])),
                    ('network', probabilities(x, weights))]:
        joint = np.cumprod(p, axis=-1)
        brier = ((joint[valid] - true[valid]) ** 2).mean()
        error = np.abs(((joint - true) * valid).sum(-1))[valid.any(-1)].mean()
        acc = ((p[eligible] >= .5) == (y[eligible] == 0)).mean()
        print(f'{name} prefix_brier={brier:.6f} length_mae={error:.5f} conditional_accuracy={acc:.4f}')


def write_header(path, weights, cost):
    def literal(v):
        return f'{v:.9e}f'

    with path.open('w') as f:
        f.write('// SPDX-License-Identifier: Apache-2.0\n')
        f.write('// Generated by train/train_acceptance.py on separate Qwen4 S4 prompts.\n')
        f.write('#pragma once\n\nnamespace q4::acceptance_weights {\n')
        for key, v in zip(('w1', 'b1', 'w2', 'b2', 'miss', 'verify'), [*weights, *cost[:2]]):
            shape = ''.join(f'[{i}]' for i in v.shape)
            f.write(f'inline constexpr float {key}{shape} = {{\n')
            for row in np.atleast_2d(v):
                values = ', '.join(map(literal, row))
                f.write(('    {' + values + '},\n') if v.ndim == 2 else ('    ' + values + '\n'))
            f.write('};\n')
        f.write(f'inline constexpr float extra_read_ms = {literal(cost[2])};\n')
        f.write(f'inline constexpr float draft_ms = {literal(cost[3])};\n')
        f.write('}  // namespace q4::acceptance_weights\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('train', type=Path)
    parser.add_argument('validation', type=Path)
    parser.add_argument('-o', '--output', type=Path, required=True)
    parser.add_argument('--evaluate', type=Path)
    args = parser.parse_args()
    train, valid = load(args.train), load(args.validation)
    if set(train[-1]) & set(valid[-1]):
        parser.error('Overlapping training and validation prompts')
    if args.evaluate:
        held = load(args.evaluate)
        if set(held[-1]) & (set(train[-1]) | set(valid[-1])):
            parser.error('Evaluation prompt in fitting set')
    cost = fit_cost(train[2])
    weights = fit(train, valid)
    print('Cost fit', cost)
    metrics(valid, weights)
    write_header(args.output, weights, cost)
    if args.evaluate:
        print('Held out')
        metrics(held, weights)


if __name__ == '__main__':
    main()
