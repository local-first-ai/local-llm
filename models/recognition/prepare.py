# SPDX-License-Identifier: Apache-2.0
"""Convert local, pinned ONNX checkpoints outside the source tree."""
import argparse
import hashlib
from pathlib import Path
import subprocess
import tempfile

import onnx

from export_speech import export
from kirin_export import compile_kirin

SHAPES = {'det': '1,3,960,960', 'rec': '1,3,48,640'}
HASHES = {
    'tokens.txt': 'f449eb28dc567533d7fa59be34e2abca8784f771850c78a47fb731a31429a1dc',
    'det.onnx': '3439588c030faea393a54515f51e983d8e155b19a2e8aba7891934c1cf0de526',
    'rec.onnx': '897a3ededb38fee0dae2c1ccee38241f37df202c9509e3abca02e9217c5ee615',
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--converter', required=True, help='MindSpore Lite converter_lite')
    parser.add_argument('--omg', help='Optional Kirin DDK compiler')
    parser.add_argument('--platform', default='kirin9050')
    args = parser.parse_args()
    src = args.source.resolve()
    out = args.output.resolve()
    out.mkdir(exist_ok=True, parents=True)
    for name, digest in HASHES.items():
        if hashlib.sha256((src / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f'Unexpected checkpoint file: {name}')
    vocab = {item.key: item.value for item in onnx.load(src / 'rec.onnx').metadata_props}['character']
    (out / 'characters.txt').write_text(vocab + '\n \n', encoding='utf-8')
    with tempfile.TemporaryDirectory(dir=out) as folder:
        speech = Path(folder)
        export(src / 'model.int8.onnx', speech, out)
        for name in ('det', 'rec', 'encoder', 'decoder'):
            graph = (src if name in SHAPES else speech) / (name + '.onnx')
            sizes = [] if name not in SHAPES else ['--inputShape=x:' + SHAPES[name], '--inputDataFormat=NCHW']
            if name not in SHAPES:
                sizes.append('--fp16=on')
            subprocess.run([args.converter, '--fmk=ONNX', '--modelFile=' + str(graph),
                            '--outputFile=' + str(out / name), '--saveType=MINDIR_LITE',
                            '--optimize=general', *sizes], check=True)
            if args.omg and name in ('det', 'encoder'):
                compile_kirin(args.omg, args.platform, name, graph, out, Path(folder), SHAPES.get(name))


if __name__ == '__main__':
    main()
