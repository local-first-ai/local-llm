# SPDX-License-Identifier: Apache-2.0
"""Compile the validated Kirin segments using standard DDK operators."""
import os
import shutil
import subprocess

import numpy as np
import onnx
from onnx import helper, numpy_helper


def specialize(graph, output):
    model = onnx.load(graph)
    nodes = []
    means = 0
    constants = {p.name: p for p in model.graph.initializer}
    for node in model.graph.node:
        if node.op_type == 'ReduceMean':
            # Avoid an incorrect axis reduction in the compiled normalization.
            attrs = {a.name: helper.get_attribute_value(a) for a in node.attribute}
            if attrs['axes'] != [-1] or attrs.get('keepdims', 1) != 1:
                raise ValueError('Expected last-axis mean with keepdims')
            channels = 560 if means < 2 else 512
            weights = np.full((channels, 1), 1.0 / channels, np.float32)
            key = f'mean_weight_{means}'
            model.graph.initializer.append(numpy_helper.from_array(weights, key))
            node = helper.make_node('MatMul', [node.input[0], key], node.output, name=node.name)
            means += 1
        elif node.op_type == 'Sub' and means % 2:
            # Keep centered values in range when squaring in FP16. Scale the
            # epsilon by the same squared factor to preserve normalization.
            factor = 1.0 / (8 if means < 4 else 64)
            key = node.output[0]
            node.output[0] = key + '_original'
            nodes.append(node)
            model.graph.initializer.append(numpy_helper.from_array(np.float32(factor), key + '_sc'))
            node = helper.make_node('Mul', [key + '_original', key + '_sc'], [key], name=key + '_scaled')
        elif node.op_type == 'Add' and means and nodes[-1].op_type == 'MatMul' and \
                nodes[-1].input[1].startswith('mean_weight_'):
            key = node.input[1]
            epsilon = numpy_helper.to_array(constants[key])
            constants[key].CopyFrom(numpy_helper.from_array(np.float32(epsilon * factor**2), key))
        nodes.append(node)
    if means != 140:
        raise ValueError('Unexpected normalization count')
    del model.graph.node[:]
    model.graph.node.extend(nodes)
    onnx.save(model, output)


def compile_kirin(omg, platform, name, graph, out, work, dimensions):
    model = graph
    if name == 'encoder':
        model = work / 'encoder_npu.onnx'
        specialize(graph, model)
    folder = work / 'compiled'
    folder.mkdir(exist_ok=True)
    label = model.stem
    base = folder / label
    command = [omg, '--model=' + str(model), '--framework=5', '--output=' + str(base),
               '--target=omc', '--platform=' + platform, '--weight_data_type=FP16',
               '--use_origin_format=true']
    if name == 'encoder':
        command.append('--save_weights_as_external_data=true')
    else:
        command.append('--input_shape=x:' + dimensions)
    subprocess.run(command, cwd=folder, env=dict(os.environ, SOC_VERSION=platform), check=True)
    if name == 'encoder':
        shutil.move(base / 'SubGraph_0.weight', out / 'SubGraph_0.weight')
        shutil.move(base / (label + '.omc'), out / 'encoder.omc')
    else:
        shutil.move(base.with_suffix('.omc'), out / (name + '.omc'))
