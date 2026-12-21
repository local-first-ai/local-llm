// SPDX-License-Identifier: Apache-2.0
// Parse untrusted model text into native text blocks. Nothing here resolves
// URLs, HTML or file paths. Unclosed inline delimiters stay readable as typed.
export class MarkdownBlock {
  kind: string;
  body: string;
  marker: string;
  indent: number;
  rows: string[][] = [];

  constructor(kind: string, body: string, marker: string = '', indent: number = 0) {
    this.kind = kind;
    this.body = body;
    this.marker = marker;
    this.indent = indent;
  }

  key(index: number): string {
    return index + ':' + this.kind + ':' + this.indent + ':' + this.marker + ':' + this.body;
  }
}

export class MarkdownRun {
  text: string;
  bold: boolean;
  italic: boolean;
  strike: boolean;
  code: boolean;
  link: boolean;
  formula: string = '';
  display: boolean = false;

  constructor(text: string, style: number) {
    this.text = text;
    this.bold = (style & 1) !== 0;
    this.italic = (style & 2) !== 0;
    this.strike = (style & 4) !== 0;
    this.code = (style & 8) !== 0;
    this.link = (style & 16) !== 0;
  }
}

function endMarker(text: string, marker: string, start: number): number {
  let pos = text.indexOf(marker, start);
  while (pos >= 0) {
    if (text[pos - 1] !== '\\' && (marker[0] === '`' || !/\s/.test(text[pos - 1]))) {
      if (marker === '**' && text[pos + 2] === '*') return pos + 1;
      return pos;
    }
    pos = text.indexOf(marker, pos + marker.length);
  }
  return -1;
}

function closingMath(text: string, marker: string, start: number): number {
  let pos = text.indexOf(marker, start);
  while (pos >= 0) {
    let slashes = 0;
    for (let j = pos - 1; j >= start && text[j] === '\\'; --j) slashes++;
    if (slashes % 2 === 0) return pos;
    pos = text.indexOf(marker, pos + marker.length);
  }
  return -1;
}

function mathRun(text: string, i: number, style: number): MarkdownRun | null {
  const pair = text.slice(i, i + 2);
  const mark = pair === '$$' || pair === '\\(' || pair === '\\[' ? pair : text[i];
  if (mark === '\\') return null;
  const start = i + mark.length;
  const close = mark === '\\(' ? '\\)' : (mark === '\\[' ? '\\]' : mark);
  const end = closingMath(text, close, start);
  if (end <= start) return null;
  if (mark === '$' && (/\s/.test(text[start]) || /\s/.test(text[end - 1]) ||
    /[0-9]/.test(text[end + 1]) || text[end + 1] === '$')) return null;
  const result = new MarkdownRun(text.slice(i, end + close.length), style);
  result.formula = text.slice(start, end).trim();
  result.display = mark === '$$' || mark === '\\[';
  return result;
}

function readInline(text: string, runs: MarkdownRun[], style: number, depth: number): void {
  if (depth >= 5) {
    runs.push(new MarkdownRun(text, style));
    return;
  }
  let plain = '';
  let i = 0;
  while (i < text.length) {
    const ch = text[i];
    if (ch === '$' || ch === '\\') {
      const math = mathRun(text, i, style);
      if (math) {
        if (plain) runs.push(new MarkdownRun(plain, style));
        plain = '';
        runs.push(math);
        i += math.text.length;
        continue;
      }
      if (ch === '\\' && (text[i + 1] === '(' || text[i + 1] === '[')) {
        plain += text.slice(i);
        break;
      }
    }
    if (ch === '\\' && i + 1 < text.length && /[\\$`*_[\]()#|!~>.+-]/.test(text[i + 1])) {
      plain += text[i + 1];
      i += 2;
      continue;
    }
    if (ch === '[' || (ch === '!' && text[i + 1] === '[')) {
      const match = /^!?\[([^\]\n]*)\]\((https?:\/\/[^\s()]+)\)/i.exec(text.slice(i));
      if (match) {
        if (plain) runs.push(new MarkdownRun(plain, style));
        plain = '';
        const label = match[1];
        const address = match[2];
        runs.push(new MarkdownRun(label && label !== address ? label + ' (' + address + ')' : address, style | 16));
        i += match[0].length;
        continue;
      }
    }
    const token = (ch === '*' || ch === '_' || ch === '`' || ch === '~')
      ? /^(\*{1,3}|_{1,3}|`+|~~)/.exec(text.slice(i)) : null;
    if (!token || (ch === '_' && i > 0 && /[a-zA-Z0-9]/.test(text[i - 1]))) {
      plain += ch;
      i++;
      continue;
    }
    const mark = token[0];
    const start = i + mark.length;
    const end = ch !== '`' && /\s/.test(text[start]) ? -1 : endMarker(text, mark, start);
    if (end <= start) {
      plain += mark;
      i = start;
      continue;
    }
    if (plain) runs.push(new MarkdownRun(plain, style));
    plain = '';
    const inner = text.slice(start, end);
    if (ch === '`') {
      runs.push(new MarkdownRun(inner, style | 8));
    } else {
      const flag = ch === '~' ? 4 : mark.length === 3 ? 3 : mark.length === 2 ? 1 : 2;
      readInline(inner, runs, style | flag, depth + 1);
    }
    i = end + mark.length;
  }
  if (plain) runs.push(new MarkdownRun(plain, style));
}

export function markdownRuns(text: string): MarkdownRun[] {
  const runs: MarkdownRun[] = [];
  readInline(text, runs, 0, 0);
  return runs;
}

function cells(line: string): string[] {
  let body = line.trim();
  if (body.startsWith('|')) body = body.slice(1);
  if (body.endsWith('|') && !body.endsWith('\\|')) body = body.slice(0, -1);
  const parts: string[] = [];
  let value = '';
  let inCode = false;
  for (let i = 0; i < body.length; i++) {
    if (body[i] === '\\' && body[i + 1] === '|') {
      value += '|';
      i++;
    } else if (body[i] === '|' && !inCode) {
      parts.push(value.trim());
      value = '';
    } else {
      if (body[i] === '`') inCode = !inCode;
      value += body[i];
    }
  }
  parts.push(value.trim());
  return parts;
}

export function markdownBlocks(source: string): MarkdownBlock[] {
  const lines = source.replace(/\r\n?/g, '\n').split('\n');
  const blocks: MarkdownBlock[] = [];
  let i = 0;
  while (i < lines.length) {
    const line = lines[i++];
    const text = line.trim();
    if (!text) continue;
    const fence = /^(`{3,}|~{3,})(.*)$/.exec(text);
    if (fence) {
      const start = i;
      while (i < lines.length) {
        const candidate = lines[i].trim();
        if (candidate.startsWith(fence[1]) && /^(`+|~+)$/.test(candidate)) break;
        i++;
      }
      blocks.push(new MarkdownBlock('code', lines.slice(start, i).join('\n'), fence[2].trim()));
      if (i < lines.length) i++;
      continue;
    }
    if (text.startsWith('$$') || text.startsWith('\\[')) {
      const close = text.startsWith('$$') ? '$$' : '\\]';
      let end = closingMath(text, close, 2);
      let body = text;
      let next = i;
      while (end < 0 && next < lines.length && body.length < 4096) {
        const part = lines[next++];
        const at = closingMath(part, close, 0);
        if (at >= 0) end = body.length + 1 + at;
        body += '\n' + part;
      }
      if (end >= 0) {
        const source = body.slice(0, end + 2);
        blocks.push(new MarkdownBlock('math', source));
        i = next;
        const rest = body.slice(end + 2).trim();
        if (rest) blocks.push(new MarkdownBlock('text', rest));
        continue;
      }
    }
    if (i < lines.length && text.includes('|') && lines[i].includes('|') && lines[i].includes('-')) {
      const head = cells(text);
      const divider = cells(lines[i]);
      if (head.length === divider.length && head.length <= 16 &&
        divider.every((cell: string) => /^:?-{3,}:?$/.test(cell))) {
        const start = i - 1;
        const rows: string[][] = [head];
        i++;
        while (i < lines.length && lines[i].includes('|')) {
          const row = cells(lines[i]);
          if (row.length !== head.length) break;
          rows.push(row);
          i++;
        }
        const table = new MarkdownBlock('table', lines.slice(start, i).join('\n'));
        table.rows = rows;
        blocks.push(table);
        continue;
      }
    }
    const heading = /^(#{1,6})\s+(.+)$/.exec(text);
    const item = /^([-+*]|\d{1,9}[.)])\s+(.+)$/.exec(text);
    if (heading) {
      blocks.push(new MarkdownBlock('heading', heading[2].replace(/\s+#+$/, ''), heading[1]));
    } else if (/^(?:(?:-\s*){3,}|(?:\*\s*){3,}|(?:_\s*){3,})$/.test(text)) {
      blocks.push(new MarkdownBlock('rule', ''));
    } else if (item) {
      const task = /^\[([ xX])\]\s+(.+)$/.exec(item[2]);
      let marker = item[1].length === 1 ? '•' : item[1];
      if (task) marker = task[1] === ' ' ? '☐' : '☑';
      blocks.push(new MarkdownBlock('item', task ? task[2] : item[2], marker, Math.min(6, line.indexOf(text))));
    } else if (text.startsWith('>')) {
      blocks.push(new MarkdownBlock('quote', text.replace(/^>\s?/, '')));
    } else {
      blocks.push(new MarkdownBlock('text', text));
    }
  }
  return blocks;
}
