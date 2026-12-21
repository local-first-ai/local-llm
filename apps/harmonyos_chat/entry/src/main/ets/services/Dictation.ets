// SPDX-License-Identifier: Apache-2.0
import { common, abilityAccessCtrl } from '@kit.AbilityKit';
import { taskpool } from '@kit.ArkTS';
import { audio } from '@kit.AudioKit';
import { transcribe as recognizeSpeech } from '../sdk/Recognition';

@Concurrent
function transcribe(dir: string, pcm: ArrayBuffer, chinese: boolean): string {
  return recognizeSpeech(dir, pcm, chinese);
}

// Audio stays in RAM. A new session invalidates pending permission, capture
// and worker callbacks, so a late transcript cannot change a different draft.
export class Dictation {
  private id: number = 0;
  private active: boolean = false;
  private capturer: audio.AudioCapturer | null = null;
  private timer: number = -1;
  private finishCapture: () => void = () => {};
  private done: (status: string) => void = () => {};

  private close(message: string): void {
    this.active = false;
    clearTimeout(this.timer);
    this.finishCapture = () => {};
    const callback = this.done;
    this.done = () => {};
    callback(message);
  }

  private async release(capture: audio.AudioCapturer): Promise<void> {
    try { capture.off('readData'); } catch {}
    try { await capture.stop(); } catch {}
    try { await capture.release(); } catch {}
  }

  cancel(): void {
    ++this.id;
    const capture = this.capturer;
    this.capturer = null;
    if (capture) this.release(capture);
    if (this.active) this.close('');
  }

  finish(): void {
    if (!this.capturer) {
      this.cancel();
      return;
    }
    this.finishCapture();
  }

  async start(context: common.UIAbilityContext, language: string, update: (text: string) => void,
    done: (status: string) => void, processing: () => void, zh: boolean): Promise<void> {
    this.cancel();
    const id = this.id;
    this.active = true;
    this.done = done;
    const dir = context.filesDir + '/recognition-v1';
    try {
      const result = await abilityAccessCtrl.createAtManager()
        .requestPermissionsFromUser(context, ['ohos.permission.MICROPHONE']);
      if (id !== this.id) return;
      if (result.authResults[0] !== 0) {
        this.close(zh ? '请在设置中允许使用麦克风。' : 'Allow microphone access in Settings to use dictation.');
        return;
      }
      const capture = await audio.createAudioCapturer({
        streamInfo: {
          samplingRate: audio.AudioSamplingRate.SAMPLE_RATE_16000, channels: audio.AudioChannel.CHANNEL_1,
          sampleFormat: audio.AudioSampleFormat.SAMPLE_FORMAT_S16LE, encodingType: audio.AudioEncodingType.ENCODING_TYPE_RAW
        },
        capturerInfo: { source: audio.SourceType.SOURCE_TYPE_MIC, capturerFlags: 0 }
      });
      if (id !== this.id) {
        await this.release(capture);
        return;
      }
      this.capturer = capture;
      const pcm = new Uint8Array(30 * 16000 * 2);
      let used = 0;
      this.finishCapture = async () => {
        if (id !== this.id || this.capturer !== capture) return;
        this.capturer = null;
        clearTimeout(this.timer);
        this.finishCapture = () => {};
        processing();
        await this.release(capture);
        if (id !== this.id) return;
        try {
          const text = used < 3200 ? '' : await taskpool.execute(transcribe, dir,
            pcm.buffer.slice(0, used - used % 2), language === 'zh-CN') as string;
          if (id !== this.id) return;
          if (text) update(text);
          this.close(text ? '' : (zh ? '没有听清，请重试。' : 'No speech detected. Try again.'));
        } catch {
          if (id === this.id) this.close(zh ? '离线语音识别不可用。' : 'Offline speech recognition unavailable.');
        }
      };
      capture.on('readData', (data: ArrayBuffer) => {
        if (id !== this.id || this.capturer !== capture) return;
        const count = Math.min(data.byteLength, pcm.length - used);
        pcm.set(new Uint8Array(data, 0, count), used);
        used += count;
        if (used === pcm.length) this.finishCapture();
      });
      await capture.start();
      if (id === this.id && this.capturer === capture) {
        this.timer = setTimeout(() => { if (id === this.id) this.finishCapture(); }, 30000);
      }
    } catch {
      if (id !== this.id) return;
      const capture = this.capturer;
      this.capturer = null;
      if (capture) this.release(capture);
      this.close(zh ? '无法使用麦克风，请重试。' : 'Could not start the microphone. Try again.');
    }
  }
}
