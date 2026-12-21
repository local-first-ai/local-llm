# SPDX-License-Identifier: Apache-2.0
"""Specialize the pinned SenseVoice Small ONNX export for fixed mobile inference."""
import hashlib
from pathlib import Path
import numpy as np
import onnx
from onnx import helper as h, numpy_helper as nh, TensorProto as T

STEPS = 176
VOCAB = 25055
SHA = 'c71f0ce00bec95b07744e116345e33d8cbbe08cef896382cf907bf4b51a2cd51'


class Encoder:
    def __init__(self, source):
        self.weights = {t.name: nh.to_array(t) for t in source.graph.initializer}
        self.nodes = []
        self.params = []

    def const(self, data):
        name = f'p{len(self.params)}'
        self.params.append(nh.from_array(np.asarray(data), name))
        return name

    def op(self, op, *inputs, **kw):
        name = f'n{len(self.nodes)}'
        self.nodes.append(h.make_node(op, list(inputs), [name], name=name, **kw))
        return name

    def reshape(self, x, *dims):
        return self.op('Reshape', x, self.const(np.asarray(dims, np.int64)))

    def norm(self, x, index):
        # Reproduce the original last-axis normalization with learned affine terms.
        def mean(v):
            return self.op('ReduceMean', v, axes=[-1], keepdims=1)
        diff = self.op('Sub', x, mean(x))
        var = mean(self.op('Mul', diff, diff))
        stdev = self.op('Sqrt', self.op('Add', var, self.const(np.float32(1e-5))))
        gain = self.const(self.weights[f'onnx::Mul_{index}'])
        bias = self.const(self.weights[f'onnx::Add_{index + 1}'])
        return self.op('Add', self.op('Mul', self.op('Div', diff, stdev), gain), bias)

    def linear(self, x, weight, layer):
        prefix = f'onnx::MatMul_{weight}'
        w = self.weights
        # Expand the released unsigned weights with their own scale and zero point.
        a = w[prefix + '_quantized'].astype(np.float32)
        a -= w[prefix + '_zero_point']
        a *= w[prefix + '_scale']
        return self.op('Add', self.op('MatMul', x, self.const(a)), self.const(w[layer + '.bias']))

    def block(self, x, base, prefix):
        op = self.op
        y = self.norm(x, base)
        qkv = self.linear(y, base + 2, prefix + '.self_attn.linear_q_k_v')
        q, k, v = [f'{qkv}_{i}' for i in range(3)]
        self.nodes.append(h.make_node('Split', [qkv], [q, k, v], axis=2, split=[512]*3, name=qkv+'_split'))

        def heads(t, perm):
            return op('Transpose', self.reshape(t, STEPS, 4, 128), perm=perm)
        q = op('Mul', heads(q, [1, 0, 2]), self.const(np.float32(128 ** -.5)))
        score = op('MatMul', q, heads(k, [1, 2, 0]))
        attn = op('Softmax', op('Add', score, self.bias), axis=2)
        y = op('Transpose', op('MatMul', attn, heads(v, [1, 0, 2])), perm=[1, 0, 2])
        y = self.linear(self.reshape(y, 1, STEPS, 512), base + 18, prefix + '.self_attn.linear_out')

        # SANM's temporal memory is a depthwise convolution over the valid values.
        valid = op('Mul', v, 'valid')
        fsmn = self.weights[prefix + '.self_attn.fsmn_block.weight'].reshape(512, 1, 1, 11)
        memory = self.reshape(op('Transpose', valid, perm=[0, 2, 1]), 1, 512, 1, STEPS)
        memory = op('Conv', memory, self.const(fsmn), group=512, kernel_shape=[1, 11],
                    pads=[0, 5, 0, 5], strides=[1, 1])
        memory = op('Transpose', self.reshape(memory, 1, 512, STEPS), perm=[0, 2, 1])
        y = op('Add', y, op('Mul', op('Add', valid, memory), 'valid'))
        if base != 11850:  # The first block projects 560 features to 512 channels.
            y = op('Add', x, y)
        ff = self.linear(self.norm(y, base + 19), base + 21, prefix + '.feed_forward.w_1')
        return op('Add', y, self.linear(op('Relu', ff), base + 22, prefix + '.feed_forward.w_2'))

    def model(self, x, result, channels):
        def value(name, width):
            return h.make_tensor_value_info(name, T.FLOAT, [1, STEPS, width])
        g = h.make_graph(self.nodes, 'sensevoice', [value(x, channels), value('valid', 1)],
                         [value(result, VOCAB if channels == 512 else 512)], self.params)
        return h.make_model(g, opset_imports=[h.make_opsetid('', 11)], ir_version=7)

    def start(self):
        self.nodes = []
        self.params = []
        self.bias = self.op('Mul', self.op('Sub', self.const(np.float32(1)), self.reshape('valid', 1, 1, STEPS)),
                            self.const(np.float32(-10000)))

    def build(self, folder):
        self.start()
        t = np.arange(1, STEPS + 1, dtype=np.float32)[:, None]
        angles = t * np.exp(-np.log(10000.) / 279 * np.arange(280))
        pos = np.concatenate((np.sin(angles), np.cos(angles)), axis=1).astype(np.float32)
        x = self.op('Add', self.op('Mul', 'features', self.const(np.float32(512 ** .5))), self.const(pos[None]))
        # Split before the later attention blocks that lose accuracy on Kirin.
        # Both backends produce the same hidden-state layout and validity mask.
        for i in range(50):
            if i == 35:
                onnx.save(self.model('features', x, 560), folder / 'encoder.onnx')
                self.start()
                x = 'hidden'
            x = self.block(x, 11850 + 23*i, 'encoder.encoders0.0' if not i else f'encoder.encoders.{i-1}')
        x = self.norm(x, 13000)
        for i in range(20):
            x = self.block(x, 13002 + 23*i, f'encoder.tp_encoders.{i}')
        logits = self.linear(self.norm(x, 13462), 13464, 'ctc.ctc_lo')
        onnx.save(self.model('hidden', logits, 512), folder / 'decoder.onnx')


def export(source, graph, assets):
    if hashlib.sha256(source.read_bytes()).hexdigest() != SHA:
        raise ValueError('Expected the pinned SenseVoice INT8 checkpoint')
    model = onnx.load(source)
    encoder = Encoder(model)
    meta = {p.key: p.value for p in model.metadata_props}
    assert (meta['lfr_window_size'], meta['lfr_window_shift']) == ('7', '6')
    embed = encoder.weights['embed.weight']
    arrays = [np.fromstring(meta[key], sep=',') for key in ('neg_mean', 'inv_stddev')]
    arrays.extend(embed[i] for i in (int(meta['lang_zh']), int(meta['lang_en']), 1, 2, int(meta['with_itn'])))
    np.stack(arrays).astype('<f4').tofile(assets / 'frontend.bin')
    with (assets / 'speech.txt').open('w', encoding='utf-8') as out:
        tokens = (source.parent / 'tokens.txt').read_text(encoding='utf-8').split('\n')
        assert len(tokens) == VOCAB + 1
        for i, line in enumerate(tokens[:-1]):
            text, index = line.rsplit(' ', 1)
            assert int(index) == i
            out.write(text.replace('▁', ' ') + '\n')
    encoder.build(graph)
