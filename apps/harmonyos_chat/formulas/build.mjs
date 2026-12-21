// SPDX-License-Identifier: Apache-2.0
import { build } from 'esbuild';
import { copyFile, mkdir } from 'node:fs/promises';
import { fileURLToPath } from 'node:url';
process.chdir(fileURLToPath(new URL('.', import.meta.url)));
const root = '../entry/src/main';
const { metafile } = await build({
  absWorkingDir: process.cwd(), entryPoints: ['render.mjs'], bundle: true, minify: true,
  format: 'esm', target: 'es2019', platform: 'browser',
  outfile: root + '/ets/services/FormulaEngine.js', metafile: true
});
if (Object.keys(metafile.inputs).some(path => path !== 'render.mjs' && !path.startsWith('node_modules/mathjax-full/'))) {
  throw new Error('Review new equation renderer dependencies before packaging');
}
await mkdir(root + '/resources/rawfile', { recursive: true });
await copyFile('node_modules/mathjax-full/LICENSE', root + '/resources/rawfile/MathJax-LICENSE.txt');
