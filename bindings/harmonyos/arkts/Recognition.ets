// SPDX-License-Identifier: Apache-2.0
// Synchronous worker API. The app supplies PCM16 or RGBA and receives plain text.
import { fileIo as fs } from '@kit.CoreFileKit';
import engine from 'libqwen4_napi.so';
import recognition from 'librecognition_napi.so';

export function transcribe(dir: string, pcm: ArrayBuffer, chinese: boolean): string {
  if (fs.accessSync(dir + '/encoder.omc') && fs.accessSync(dir + '/SubGraph_0.weight')) {
    try {
      return engine.withNpuMemory(300, (): string => recognition.speech(dir, pcm, chinese, true)).trim();
    } catch {
      // The accelerator may be busy or the graph incompatible with this device.
    }
  }
  return recognition.speech(dir, pcm, chinese, false).trim();
}

export function readPage(dir: string, pixels: ArrayBuffer, width: number, height: number): string {
  if (fs.accessSync(dir + '/det.omc')) {
    try {
      return engine.withNpuMemory(112, (): string =>
        recognition.page(dir, pixels, width, height, true)).trim();
    } catch {
      // Retry with the portable MindSpore Lite models.
    }
  }
  return recognition.page(dir, pixels, width, height, false).trim();
}
