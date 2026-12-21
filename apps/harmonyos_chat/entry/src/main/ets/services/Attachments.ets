// SPDX-License-Identifier: Apache-2.0
import { common } from '@kit.AbilityKit';
import { taskpool, util } from '@kit.ArkTS';
import { fileIo as fs, picker } from '@kit.CoreFileKit';
import { readPage } from '../sdk/Recognition';
import { image } from '@kit.ImageKit';
import { pdfService } from '@kit.PDFKit';

export class AttachmentError extends Error {}

export class Attachment {
  private static nextId: number = 1;
  readonly importId: number = Attachment.nextId++;
  name: string;
  text: string;
  note: string;
  noteZh: string;

  constructor(name: string, text: string, note: string, noteZh: string) {
    this.name = name;
    this.text = text;
    this.note = note;
    this.noteZh = noteZh;
  }
}

interface PdfRead {
  status: pdfService.ParseResult;
  text: string;
  total: number;
  imported: number;
  recognized: number;
  failed: boolean;
  clipped: boolean;
}

// Keep native objects on the worker. Render at most one page at a time.
@Concurrent
async function extractPdf(path: string, dir: string): Promise<PdfRead> {
  const render = async (page: pdfService.PdfPage): Promise<image.PixelMap> => {
    const width = page.getWidth();
    const height = page.getHeight();
    if (!(width > 0 && height > 0 && Number.isFinite(width) && Number.isFinite(height))) {
      throw new Error('Invalid PDF page size');
    }
    const scale = 1800 / Math.max(width, height);
    const matrix = new pdfService.PdfMatrix();
    matrix.x = 0;
    matrix.y = 0;
    matrix.width = Math.max(1, Math.round(width * scale));
    matrix.height = Math.max(1, Math.round(height * scale));
    matrix.rotate = 0;
    // Normalize PDF Kit's BGRA output before the native RGB preprocessing step.
    const rendered = page.getCustomPagePixelMap(matrix, false, false);
    try {
      const info = await rendered.getImageInfo();
      const buffer = new ArrayBuffer(rendered.getPixelBytesNumber());
      await rendered.readPixelsToBuffer(buffer);
      return image.createPixelMap(buffer, {
        size: info.size, srcPixelFormat: info.pixelFormat, pixelFormat: image.PixelMapFormat.RGBA_8888
      });
    } finally {
      await rendered.release();
    }
  };

  const recognize = async (page: pdfService.PdfPage): Promise<string> => {
    const pixels = await render(page);
    try {
      const info = await pixels.getImageInfo();
      const buffer = new ArrayBuffer(info.size.width * info.size.height * 4);
      await pixels.readPixelsToBuffer(buffer);
      const width = info.size.width;
      const height = info.size.height;
      return readPage(dir, buffer, width, height);
    } finally {
      await pixels.release();
    }
  };

  const doc = new pdfService.PdfDocument();
  const result: PdfRead = {
    status: pdfService.ParseResult.PARSE_SUCCESS, text: '', total: 0, imported: 0,
    recognized: 0, failed: false, clipped: false
  };
  try {
    result.status = doc.loadDocument(path);
    if (result.status !== pdfService.ParseResult.PARSE_SUCCESS) {
      return result;
    }
    result.total = doc.getPageCount();
    const limit = 128000;
    for (let i = 0; i < Math.min(30, result.total) && result.text.length < limit; ++i) {
      const header = `\n[Page ${i + 1}]\n`;
      const remaining = limit - result.text.length - header.length - 1;
      if (remaining <= 0) {
        break;
      }
      try {
        const page = doc.getPage(i);
        try {
          let part = '';
          try {
            part = page.getTextContent().replace(/\u0000/g, '').trim();
          } catch {
            // Some readers can render a page even if its text layer is unusable.
          }
          if (!/[^\s\uFFFD]/.test(part)) {
            part = await recognize(page);
            if (part) {
              result.recognized++;
            }
          }
          if (part) {
            result.clipped = part.length > remaining;
            result.text += header + part.slice(0, remaining) + '\n';
            result.imported++;
          }
        } finally {
          page.release();
        }
      } catch {
        // Preserve other pages and flag the incomplete import.
        result.failed = true;
      }
    }
    return result;
  } finally {
    doc.releaseDocument();
  }
}

function pdfAttachment(name: string, result: PdfRead, zh: boolean): Attachment {
  switch (result.status) {
    case pdfService.ParseResult.PARSE_ERROR_PASSWORD:
      throw new AttachmentError(zh ? '此 PDF 需要密码。请选择已解锁的副本。' :
        'This PDF requires a password. Choose an unlocked copy.');
    case pdfService.ParseResult.PARSE_ERROR_FORMAT:
      throw new AttachmentError(zh ? 'PDF 格式无效或文件已损坏。请重新导出。' :
        'Invalid or damaged PDF. Try exporting it again.');
    case pdfService.ParseResult.PARSE_ERROR_CERT:
      throw new AttachmentError(zh ? '无法打开受保护的 PDF。' : 'Cannot open this protected PDF.');
    case pdfService.ParseResult.PARSE_SUCCESS:
      break;
    default:
      throw new AttachmentError(zh ? '无法打开 PDF。请确认文件已下载完成。' :
        'Could not open this PDF. Check that the download is complete.');
  }
  if (!result.imported) {
    if (result.failed) {
      throw new AttachmentError(zh ? '本机未能读取 PDF 页面。请尝试带文字层的副本。' :
        'Could not read the PDF pages on this device. Try a copy with selectable text.');
    }
    throw new AttachmentError(zh ? '在 PDF 前 30 页中没有识别到文字。' :
      'No text detected in the first 30 pages of this PDF.');
  }
  return new Attachment(name, result.text.trim(), pdfNote(result, false), pdfNote(result, true));
}

function pdfNote(result: PdfRead, zh: boolean): string {
  const pages = `${result.imported}/${result.total}`;
  let note = zh ? `已读取 ${pages} 页` : `Read ${pages} pages`;
  if (result.clipped || result.imported < result.total) {
    note += zh ? ' · 仅部分内容' : ' · Partial import';
  }
  if (result.recognized) {
    note += zh ? ' · 已识别图片文字，请核对' : ' · Check scanned text for errors';
  }
  return note;
}

async function documentText(file: fs.File, size: number, cache: string, zh: boolean, dir: string): Promise<Attachment> {
  const name = file.name;
  if (name.toLowerCase().endsWith('.pdf')) {
    if (size > 16 * 1024 * 1024) {
      throw new AttachmentError(zh ? '请选择不超过 16 MiB 的 PDF。' : 'Choose a PDF up to 16 MiB.');
    }
    const path = `${cache}/${util.generateRandomUUID()}.pdf`;
    try {
      await fs.copyFile(file.fd, path);
      if ((await fs.stat(path)).size !== size) {
        throw new AttachmentError(zh ? 'PDF 读取不完整，请重试。' : 'Incomplete PDF copy. Try again.');
      }
      const result = await taskpool.execute(extractPdf, path, dir) as PdfRead;
      return pdfAttachment(name, result, zh);
    } finally {
      if (await fs.access(path)) {
        await fs.unlink(path);
      }
    }
  }
  if (!/\.(txt|md|log|csv|tsv|json|jsonl|xml|yaml|yml|py|js|ts|ets|cpp|h)$/i.test(name)) {
    throw new AttachmentError('Choose a UTF-8 text file or a PDF.');
  }
  if (size > 512 * 1024) {
    throw new AttachmentError('Choose a text file under 512 KiB.');
  }
  const bytes = new Uint8Array(size);
  let offset = 0;
  while (offset < size) {
    const part = new ArrayBuffer(Math.min(65536, size - offset));
    const count = await fs.read(file.fd, part);
    if (!count) {
      throw new AttachmentError('Could not read the entire file.');
    }
    bytes.set(new Uint8Array(part, 0, count), offset);
    offset += count;
  }
  let text = '';
  try {
    text = util.TextDecoder.create('utf-8', { fatal: true }).decodeToString(bytes).trim();
  } catch {
    throw new AttachmentError('Save this file as UTF-8 text first.');
  }
  if (!text || text.includes('\u0000')) {
    throw new AttachmentError('Choose a non-empty UTF-8 text file.');
  }
  return new Attachment(name, text, 'Local text', '本地文本');
}

export async function pickAttachment(context: common.UIAbilityContext, zh: boolean = false): Promise<Attachment | null> {
  const uris = await new picker.DocumentViewPicker(context).select({ maxSelectNumber: 1 });
  if (!uris || !uris.length) {
    return null;
  }
  const file = await fs.open(uris[0], fs.OpenMode.READ_ONLY);
  try {
    const size = (await fs.stat(file.fd)).size;
    if (size <= 0) {
      throw new AttachmentError(zh ? '文件为空，请选择其他文件。' : 'Choose a non-empty local file.');
    }
    return await documentText(file, size, context.cacheDir, zh, context.filesDir + '/recognition-v1');
  } finally {
    await fs.close(file);
  }
}
