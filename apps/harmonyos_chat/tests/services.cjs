// SPDX-License-Identifier: Apache-2.0
// Portable service tests. The SDK build checks ArkTS types separately.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const { test } = require('node:test');
const ts = require('typescript');

function load(name, kits) {
  const file = name === 'Recognition' && process.env.LOCAL_LLM_HARMONY_SDK
    ? path.join(process.env.LOCAL_LLM_HARMONY_SDK, 'arkts/Recognition.ets')
    : path.join(__dirname, '../entry/src/main/ets', name === 'Recognition' ? 'sdk' : 'services', name + '.ets');
  const source = fs.readFileSync(file, 'utf8').replace(/^@Concurrent$/m, '');
  const { outputText } = ts.transpileModule(source, {
    compilerOptions: { module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2020 }
  });
  const result = {};
  new Function('exports', 'require', outputText)(result, id => {
    if (id === '../sdk/Recognition') return load('Recognition', kits);
    assert.ok(kits[id], 'Unexpected service ' + id);
    return kits[id];
  });
  return result;
}

test('app language follows the system by default and respects explicit overrides', () => {
  const { useChinese, languageLabel, bannerText } = load('AppLanguage', {});
  for (const locale of ['zh', 'zh-Hans-CN', 'zh_TW', 'en-US', 'fr-FR']) {
    assert.equal(useChinese('system', locale), locale.startsWith('zh'));
    assert.equal(useChinese('en', locale), false);
    assert.equal(useChinese('zh', locale), true);
  }
  assert.equal(useChinese('unknown', 'zh-CN'), true);
  assert.equal(languageLabel('system', false), 'Follow system');
  assert.equal(languageLabel('system', true), '跟随系统');
  assert.equal(languageLabel('en', true), 'English');
  assert.equal(languageLabel('zh', false), '简体中文');
  for (const key of ['missing', 'load', 'attachment', 'busy', 'shorten', 'reply']) {
    assert.match(bannerText(key, true), /[一-龥]/);
    assert.match(bannerText(key, false), /[A-Za-z]/);
  }
});

test('dictation captures bounded PCM, releases before inference and discards cancelled results', async () => {
  let read, starts = 0, releases = 0, permission = 0, invoked = 0;
  let hold = false, finish;
  const capture = {
    on(event, fn) { assert.equal(event, 'readData'); read = fn; },
    off() {}, async start() { starts++; }, async stop() {}, async release() { releases++; }
  };
  const events = [];
  const { Dictation } = load('Dictation', {
    '@kit.AbilityKit': { abilityAccessCtrl: { createAtManager: () => ({
      requestPermissionsFromUser: async () => ({ authResults: [permission] })
    }) } },
    '@kit.AudioKit': { audio: {
      AudioSamplingRate: { SAMPLE_RATE_16000: 16000 }, AudioChannel: { CHANNEL_1: 1 },
      AudioSampleFormat: { SAMPLE_FORMAT_S16LE: 1 }, AudioEncodingType: { ENCODING_TYPE_RAW: 0 },
      SourceType: { SOURCE_TYPE_MIC: 0 },
      async createAudioCapturer(options) {
        assert.equal(options.streamInfo.samplingRate, 16000);
        return capture;
      }
    } },
    '@kit.CoreFileKit': { fileIo: { accessSync: () => true } },
    '@kit.ArkTS': { taskpool: { execute: async (fn, ...args) => {
      if (hold) await new Promise(resolve => { finish = resolve; });
      return fn(...args);
    } } },
    'libqwen4_napi.so': { default: { withNpuMemory(mib, run) { assert.ok(mib > 0); return run(); } } },
    'librecognition_napi.so': { default: {
      speech(dir, pcm, chinese, npu) {
        invoked++;
        assert.ok(releases >= 1);
        assert.equal(dir, './recognition-v1');
        assert.equal(pcm.byteLength, 960000);
        assert.equal(chinese, true);
        events.push(npu);
        if (npu) throw new Error('incompatible graph');
        return '你好';
      }
    } }
  });
  const mic = new Dictation();
  const updates = [];
  const start = () => mic.start({ filesDir: '.' }, 'zh-CN', text => updates.push(text), () => {}, () => {}, false);
  const tick = () => new Promise(resolve => setImmediate(resolve));
  await start();
  read(new ArrayBuffer(960100));
  await tick();
  assert.deepEqual(updates, ['你好']);
  assert.deepEqual(events, [true, false]);
  hold = true;
  await start();
  read(new ArrayBuffer(960000));
  await tick();
  mic.cancel();
  finish();
  await tick();
  assert.equal(invoked, 4);
  assert.deepEqual(updates, ['你好']);
  await start();
  mic.cancel();
  read(new ArrayBuffer(960000));
  await tick();
  assert.equal(releases, 3);
  assert.equal(invoked, 4);
  const pending = start();
  mic.cancel();
  await pending;
  permission = -1;
  await start();
  assert.equal(starts, 3);
});

function files(name, data, events, pdf = {}) {
  let offset = 0;
  const io = {
    OpenMode: { READ_ONLY: 0 },
    open: async () => ({ fd: 1, name }),
    stat: async () => ({ size: data.length }),
    read: async (fd, buffer) => {
      const part = data.subarray(offset, offset + 3);
      new Uint8Array(buffer).set(part);
      offset += part.length;
      return part.length;
    },
    close: async () => events.push('close'),
    access: async () => true,
    accessSync: () => !!pdf.npu,
    copyFile: async () => events.push('copy'),
    unlink: async () => events.push('unlink')
  };
  const kits = {
    '@kit.CoreFileKit': { fileIo: io, picker: { DocumentViewPicker: class {
      async select() { return ['local']; }
    } } },
    '@kit.ArkTS': {
      util: { TextDecoder: { create: (...args) => ({ decodeToString: bytes => new TextDecoder(...args).decode(bytes) }) }, generateRandomUUID: () => 'id' },
      taskpool: { execute: async (fn, ...args) => fn(...args) }
    },
    '@kit.ImageKit': { image: {
      PixelMapFormat: { RGBA_8888: 3 },
      async createPixelMap(buffer, options) {
        assert.equal(options.srcPixelFormat, 4);
        assert.equal(options.pixelFormat, 3);
        return {
          getImageInfo: async () => ({size: options.size}),
          readPixelsToBuffer: async dst => { dst.value = buffer.value; },
          release: async () => events.push('pixels')
        };
      }
    } },
    'libqwen4_napi.so': { default: { withNpuMemory(mib, run) { assert.ok(mib > 0); return run(); } } },
    'librecognition_napi.so': { default: {
      page(dir, buffer, w, h, npu) {
        assert.equal(dir, './recognition-v1');
        assert.equal(buffer.byteLength, w * h * 4);
        events.push(npu ? 'npu' : 'ocr');
        if (buffer.value instanceof Error) throw buffer.value;
        return buffer.value;
      }
    } },
    '@kit.PDFKit': { pdfService: {
      ParseResult: { PARSE_SUCCESS: 0, PARSE_ERROR_FORMAT: 2, PARSE_ERROR_PASSWORD: 3 },
      PdfMatrix: class {},
      PdfDocument: class {
        loadDocument() { return pdf.status || 0; }
        getPageCount() { return pdf.pages.length; }
        getPage(i) {
          const [text, value] = pdf.pages[i];
          return {
            getTextContent() {
              if (text instanceof Error) throw text;
              return text;
            },
            getWidth: () => 400,
            getHeight: () => 800,
            getCustomPagePixelMap(matrix) {
              assert.equal(matrix.width, 900);
              assert.equal(matrix.height, 1800);
              return {
                getImageInfo: async () => ({ size: matrix, pixelFormat: 4 }),
                getPixelBytesNumber: () => 4,
                readPixelsToBuffer: async buffer => {
                  if (pdf.renderError) throw new Error('render');
                  buffer.value = value;
                },
                release: async () => events.push('render')
              };
            },
            release() { events.push('page'); }
          };
        }
        releaseDocument() { events.push('doc'); }
      }
    } },
  };
  return load('Attachments', kits).pickAttachment({ cacheDir: '.', filesDir: '.' });
}

test('two imports with identical display names have distinct identities', async () => {
  const item = await files('report.txt', Buffer.from('first'), []);
  const replacement = new item.constructor('report.txt', 'second', '', '');
  assert.ok(item.importId > 0);
  assert.notEqual(item.importId, replacement.importId);
});

test('partial reads preserve UTF-8 characters and invalid or large inputs fail closed', async () => {
  const events = [];
  const item = await files('notes.md', Buffer.from('hi 你好 👋'), events);
  assert.equal(item.text, 'hi 你好 👋');
  assert.equal(item.note, 'Local text');
  assert.equal(item.noteZh, '本地文本');
  await assert.rejects(files('notes.txt', Buffer.from([255]), events), /UTF-8/);
  await assert.rejects(files('large.csv', Buffer.alloc(524289), events), /512 KiB/);
  assert.deepEqual(events, ['close', 'close', 'close']);
});

test('PDF text stays in page order and only unreadable layers use offline OCR', async () => {
  const events = [];
  const item = await files('sample.PDF', Buffer.from('test'), events, {
    pages: [['原文'], ['\0 \uFFFD', 'scan'], [new Error('text layer'), 'last']]
  });
  assert.equal(item.text, '[Page 1]\n原文\n\n[Page 2]\nscan\n\n[Page 3]\nlast');
  assert.match(item.note, /3\/3.*scanned/);
  assert.match(item.noteZh, /3\/3.*识别图片文字/);
  assert.deepEqual(events, ['copy', 'page', 'render', 'ocr', 'pixels', 'page', 'render', 'ocr', 'pixels', 'page', 'doc', 'unlink', 'close']);
});

test('scanned pages use the accelerator when a graph is present', async () => {
  const events = [];
  const item = await files('test.pdf', Buffer.from('test'), events, { pages: [['', 'scan']], npu: true });
  assert.match(item.text, /scan/);
  assert.deepEqual(events, ['copy', 'render', 'npu', 'pixels', 'page', 'doc', 'unlink', 'close']);
});

test('PDF errors distinguish protected, invalid, blank and failed recognition', async () => {
  for (const [status, message] of [[2, /Invalid/], [3, /password/]]) {
    const events = [];
    await assert.rejects(files('test.pdf', Buffer.from('test'), events, { status }), message);
    assert.deepEqual(events, ['copy', 'doc', 'unlink', 'close']);
  }
  const failed = [];
  await assert.rejects(files('test.pdf', Buffer.from('test'), failed, {
    pages: [['']], renderError: true
  }), /Could not read/);
  assert.deepEqual(failed, ['copy', 'render', 'page', 'doc', 'unlink', 'close']);
  for (const [value, message] of [['', /No text/], [new Error('private data'), /Could not read/]]) {
    const events = [];
    await assert.rejects(files('test.pdf', Buffer.from('test'), events, { pages: [['', value]] }), message);
    assert.deepEqual(events, ['copy', 'render', 'ocr', 'pixels', 'page', 'doc', 'unlink', 'close']);
  }
});

test('incomplete PDF imports are marked and never exceed page and character limits', async () => {
  const read = pages => files('test.pdf', Buffer.from('test'), [], { pages });
  const partial = await read([['', new Error('offline')], ['second']]);
  assert.match(partial.note, /1\/2.*Partial/);
  assert.equal(partial.text, '[Page 2]\nsecond');
  const pages = await read(Array(31).fill(['short']));
  assert.match(pages.note, /30\/31.*Partial/);
  assert.doesNotMatch(pages.text, /Page 31/);
  const clipped = await read([['a'.repeat(128000)]]);
  assert.ok(clipped.text.length <= 128000);
  assert.match(clipped.note, /Partial/);
});

test('unsupported files are rejected and closed', async () => {
  const events = [];
  await assert.rejects(files('sample.jpg', Buffer.from('test'), events), /UTF-8/);
  assert.deepEqual(events, ['close']);
});

test('send only complete chat pairs and supply the attachment separately', () => {
  let args;
  const { ChatEngine } = load('ChatEngine', {
    'libqwen4_napi.so': { default: { startGenerate: (...input) => { args = input; return true; } } }
  });
  const messages = [
    { role: 'user', plainText: 'race' }, { role: 'compare' },
    { role: 'user', plainText: 'cancelled' }, { role: 'assistant', plainText: 'partial', interrupted: true },
    { role: 'user', plainText: 'unanswered' }, { role: 'assistant', plainText: '  \n', thinkText: 'thinking' },
    { role: 'user', plainText: 'first' }, { role: 'assistant', plainText: 'second' },
    { role: 'user', plainText: 'third', sourceName: 'private' }, { role: 'assistant', streaming: true }
  ];
  new ChatEngine().generate(messages, { mode: 'ar', blockSize: 1 }, 16, 'source', 'off', () => {});
  assert.deepEqual(JSON.parse(args[0]).map(m => m.content), ['first', 'second', 'third']);
  assert.equal(args[6], 'source');
  assert.equal(args[7], 'off');
});

test('thinking choice applies per request without reducing the reply limit', () => {
  let args;
  const capture = (...input) => { args = input; return true; };
  const { ChatEngine } = load('ChatEngine', {
    'libqwen4_napi.so': { default: { startGenerate: capture, startCompare: capture } }
  });
  const engine = new ChatEngine();
  const mode = { mode: 'dflash2', blockSize: 6 };
  const messages = [{ role: 'user', plainText: 'hi' }, { role: 'assistant', streaming: true }];
  const receive = () => {};
  for (const choice of ['brief', 'full', 'off']) {
    engine.generate(messages, mode, 4096, '', choice, receive);
    assert.deepEqual(args.slice(1), ['dflash2', 4096, 6, true, receive, '', choice]);
    engine.compare('hi', mode, 4096, choice, receive);
    assert.deepEqual(args, ['hi', 'dflash2', 160, 6, true, receive, choice]);
  }
});

test('Markdown supports Chinese text and keeps unfinished tokens visible', () => {
  const { markdownBlocks, markdownRuns } = load('Markdown', {});
  const blocks = markdownBlocks('# 旅行建议\n\n## 第一天\n- **上午**：散步\n  1. 公园\n> 带伞\n---\n- [x] 车票');
  assert.deepEqual(blocks.map(b => b.kind), ['heading', 'heading', 'item', 'item', 'quote', 'rule', 'item']);
  assert.equal(blocks[3].indent, 2);
  assert.equal(blocks[6].marker, '☑');
  const spans = markdownRuns(blocks[2].body);
  assert.equal(spans[0].text, '上午');
  assert.equal(spans[0].bold, true);
  assert.equal(spans[1].text, '：散步');
  assert.equal(markdownRuns('**上午*').map(x => x.text).join(''), '**上午*');
  assert.equal(markdownRuns('name_with_underscores').map(x => x.text).join(''), 'name_with_underscores');
  assert.equal(markdownRuns('*text*')[0].italic, true);
  assert.equal(markdownRuns('~~old~~')[0].strike, true);
  assert.equal(markdownRuns('\\*literal\\*')[0].text, '*literal*');
  assert.equal(markdownBlocks('Repeat\nRepeat')[0].key(0) === markdownBlocks('Repeat\nRepeat')[1].key(1), false);
});

test('Markdown preserves source code, escaped table cells and link destinations', () => {
  const { markdownBlocks, markdownRuns } = load('Markdown', {});
  const code = markdownBlocks('~~~ts\n  let x = "**abc**"\n\n  x++;');
  assert.equal(code[0].kind, 'code');
  assert.equal(code[0].body, '  let x = "**abc**"\n\n  x++;');
  assert.equal(markdownRuns('`**x**`')[0].text, '**x**');
  const table = markdownBlocks('| Name | Value |\n| :--- | ---: |\n| a\\|b | `x|y` |\n\nDone');
  assert.deepEqual(table[0].rows, [['Name', 'Value'], ['a|b', '`x|y`']]);
  assert.equal(table[1].body, 'Done');
  assert.equal(markdownRuns('[site](https://example.org)')[0].text, 'site (https://example.org)');
  assert.equal(markdownRuns('[file](file:///local)')[0].link, false);
  assert.equal(markdownRuns('<script>ignored()</script>')[0].text, '<script>ignored()</script>');
});

test('the thinking preview stays compact when a stream grows', () => {
  const { activityPreview } = load('ReplyProgress', {});
  assert.equal(activityPreview('  short\n  text  '), 'short text');
  const preview = activityPreview('a'.repeat(500) + '🌱' + 'x'.repeat(59));
  assert.equal(preview, '…' + 'x'.repeat(59));
  assert.equal(activityPreview('中文'.repeat(10000)).length, 61);
});

test('TeX math delimiters are independent of Markdown and money', () => {
  const { markdownRuns, markdownBlocks } = load('Markdown', {});
  const inline = markdownRuns('设 $x_1+x_2$ 和 \\(y^2\\) 为两式。');
  assert.deepEqual(inline.filter(r => r.formula).map(r => r.formula), ['x_1+x_2', 'y^2']);
  for (const plain of ['Price $10 and $25', '\\$2.50', '`$x$`', 'before $x^2', '\\(x^2']) {
    assert.equal(markdownRuns(plain).some(r => !!r.formula), false);
  }
  const lines = markdownBlocks('$$\n\\frac{1}{2}\n$$\n\\[x^2\\]\n~~~tex\n$x$\n~~~');
  assert.deepEqual(lines.map(b => b.kind), ['math', 'math', 'code']);
  assert.equal(markdownRuns(lines[0].body)[0].formula, '\\frac{1}{2}');
  assert.equal(markdownRuns(lines[1].body)[0].display, true);
  assert.equal(lines[2].body, '$x$');
});

test('frog tap plays a single decoded clip and releases on completion, cancellation or error', async () => {
  const pools = [], closed = [], played = [];
  let fail = false;
  const resources = {
    getRawFdSync(name) {
      assert.equal(name, 'naiwa_laugh.mp3');
      return { fd: 3, offset: 812, length: 49732 };
    },
    closeRawFdSync(name) { closed.push(name); }
  };
  const { FrogLaugh } = load('FrogLaugh', {
    '@kit.AudioKit': { audio: { StreamUsage: { STREAM_USAGE_MUSIC: 1 } } },
    '@kit.MediaKit': { media: { async createSoundPool(count, info) {
      assert.equal(count, 1);
      assert.equal(info.usage, 1);
      const pool = {
        released: 0,
        on(event, handler) { this[event] = handler; },
        async load(...args) { this.args = args; if (fail) throw Error('load failed'); return 7; },
        async play(id, options) { played.push([id, options.loop]); return 1; },
        async release() { this.released++; }
      };
      pools.push(pool);
      return pool;
    } } }
  });
  const laugh = new FrogLaugh();
  assert.equal(pools.length, 0);
  await Promise.all([laugh.play(resources), laugh.play(resources)]);
  assert.equal(pools.length, 1);
  assert.deepEqual(pools[0].args, [3, 812, 49732]);
  assert.deepEqual(played, []);
  pools[0].loadComplete(7);
  await laugh.play(resources);
  assert.equal(pools.length, 1);
  assert.deepEqual(played, [[7, 0]]);
  pools[0].playFinished();
  assert.equal(pools[0].released, 1);
  const pending = laugh.play(resources);
  laugh.stop();
  await pending;
  assert.equal(pools[1].released, 1);
  await laugh.play(resources);
  laugh.stop();
  pools[2].loadComplete(7);
  assert.equal(pools[2].released, 1);
  fail = true;
  await laugh.play(resources);
  assert.equal(pools[3].released, 1);
  fail = false;
  await laugh.play(resources);
  pools[3].error();
  pools[4].loadComplete(7);
  laugh.stop();
  assert.deepEqual(played, [[7, 0], [7, 0]]);
  assert.deepEqual(closed, Array(4).fill('naiwa_laugh.mp3'));
  assert.ok(pools.every(pool => pool.released === 1));
});

test('frog animation starts on tap, cues audio once, and cancels both timers on interruption', () => {
  const { FrogLaugh } = load('FrogLaugh', { '@kit.AudioKit': {}, '@kit.MediaKit': {} });
  const frog = new FrogLaugh(), events = [], timers = new Map();
  const originalSet = global.setTimeout, originalClear = global.clearTimeout;
  try {
    let next = 0;
    global.setTimeout = (fn, delay) => { timers.set(++next, { fn, delay }); return next; };
    global.clearTimeout = id => timers.delete(id);
    const tap = () => frog.start({}, active => events.push(active ? 'motion' : 'rest'));
    frog.play = () => events.push('sound');
    tap();
    tap();
    assert.deepEqual(events, ['motion']);
    assert.deepEqual([...timers.values()].map(item => item.delay), [300, 4470]);
    frog.stop();
    assert.equal(timers.size, 0);
    tap();
    for (const { fn } of timers.values()) fn();
    assert.deepEqual(events, ['motion', 'rest', 'motion', 'sound', 'rest']);
    assert.equal(timers.size, 0);
  } finally {
    global.setTimeout = originalSet;
    global.clearTimeout = originalClear;
  }
});
