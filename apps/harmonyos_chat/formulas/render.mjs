// SPDX-License-Identifier: Apache-2.0
import { mathjax } from 'mathjax-full/js/mathjax.js';
import { TeX } from 'mathjax-full/js/input/tex.js';
import { SVG } from 'mathjax-full/js/output/svg.js';
import { liteAdaptor } from 'mathjax-full/js/adaptors/liteAdaptor.js';
import { RegisterHTMLHandler } from 'mathjax-full/js/handlers/html.js';
import 'mathjax-full/js/input/tex/ams/AmsConfiguration.js';

const adaptor = liteAdaptor();
RegisterHTMLHandler(adaptor);
const output = new SVG({ fontCache: 'none', internalSpeechTitles: false });

// Model input is untrusted. Keep the TeX vocabulary local, disable macro
// definitions and never pass through HTML, links, CSS or external resources.
export function typeset(tex, display) {
  if (!tex.trim() || tex.length > 2048 || /\\(?:def|gdef|let|csname|newcommand|renewcommand|newenvironment|require|input|include|url|href|html|style|class|cssId|unicode|verb|color|bbox|label|ref|tag)/i.test(tex)) return null;
  try {
    const input = new TeX({ packages: ['base', 'ams'], maxMacros: 256, maxBuffer: 4096,
      formatError: (_, err) => { throw err; } });
    const doc = mathjax.document('', { InputJax: input, OutputJax: output });
    const node = adaptor.firstChild(doc.convert(tex, { display, em: 16, ex: 8, containerWidth: 480 }));
    const view = adaptor.getAttribute(node, 'viewBox').split(/\s+/).map(Number);
    const width = view[2] / 1000;
    const height = view[3] / 1000;
    if (!(width > 0 && width <= 150 && height > 0 && height <= 48)) return null;
    const svg = adaptor.outerHTML(node).replace(/currentColor/g, '#1C2335')
      .replace(/ style="[^"]*"/g, '')
      .replace(/width="[^"]*"/, 'width="' + Math.ceil(64 * width) + '"')
      .replace(/height="[^"]*"/, 'height="' + Math.ceil(64 * height) + '"');
    if (svg.length > 350000 || /<(?!\/?(?:svg|g|path|rect|line|polygon|polyline|text|title)\b)|\shref=|url\(|data-mjx-error/i.test(svg)) return null;
    return { svg, width, height };
  } catch {
    return null;
  }
}
