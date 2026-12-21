// SPDX-License-Identifier: Apache-2.0
import assert from 'node:assert/strict';
import { test } from 'node:test';
import { typeset } from './render.mjs';

test('TeX and AMS expressions become self-contained vector paths', () => {
  for (const tex of ['x^2', 'E=mc^2', '\\frac{-b\\pm\\sqrt{b^2-4ac}}{2a}', '\\int_0^1 x^2\\,dx',
    '\\begin{pmatrix}1&0\\\\0&1\\end{pmatrix}', '\\sum_{i=1}^{n} i', '\\lim_{x\\to 0}\\frac{\\sin x}{x}']) {
    const svg = typeset(tex, true);
    assert.ok(svg?.width && svg?.height, tex);
    assert.match(svg.svg, /<path /);
    assert.doesNotMatch(svg.svg, /<script|<image|href=|foreignObject|data-mjx-error/);
  }
});

test('unsupported, oversized and invalid math falls back to original text', () => {
  for (const tex of ['\\badcommand{123}', 'x'.repeat(2049), '\\frac{', '\\input{document}',
    '\\href{https://example.org}{link}', '\\require{html}', '\\def\\f{foo}']) {
    assert.equal(typeset(tex, false), null);
  }
});
