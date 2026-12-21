// SPDX-License-Identifier: Apache-2.0
import { audio } from '@kit.AudioKit';
import { resourceManager } from '@kit.LocalizationKit';
import { media } from '@kit.MediaKit';

const CLIP = 'naiwa_laugh.mp3';

export class FrogLaugh {
  private cancel: (() => void) | null = null;

  private show: ((active: boolean) => void) | null = null;
  private soundTimer: number = -1;
  private endTimer: number = -1;

  start(resources: resourceManager.ResourceManager, show: (active: boolean) => void): void {
    if (this.show) return;
    this.show = show;
    show(true);
    // The mouth opens after the first ten frames. Keep the final resting
    // pose visible through the audio tail, even when playback is muted.
    this.soundTimer = setTimeout(() => { this.play(resources); }, 300);
    this.endTimer = setTimeout(() => { this.stop(); }, 4470);
  }

  stop(): void {
    clearTimeout(this.soundTimer);
    clearTimeout(this.endTimer);
    const show = this.show;
    this.show = null;
    if (show) show(false);
    if (this.cancel) this.cancel();
  }

  private async play(resources: resourceManager.ResourceManager): Promise<void> {
    if (this.cancel) return;
    let pool: media.SoundPool | null = null;
    let open = false;
    let cancelled = false;
    const finish = (): void => {
      if (cancelled) return;
      cancelled = true;
      this.cancel = null;
      clearTimeout(timer);
      if (open) {
        try { resources.closeRawFdSync(CLIP); } catch {}
      }
      if (pool) pool.release().catch(() => {});
    };
    this.cancel = finish;
    // Bound the lifetime even if the decoder never signals completion.
    const timer = setTimeout(finish, 8000);
    try {
      const current = await media.createSoundPool(1, {
        usage: audio.StreamUsage.STREAM_USAGE_MUSIC, rendererFlags: 0
      });
      if (cancelled) {
        await current.release();
        return;
      }
      pool = current;
      current.on('error', finish);
      current.on('playFinished', finish);
      current.on('loadComplete', (id: number) => {
        if (!cancelled) current.play(id, { loop: 0 }).catch(finish);
      });
      const file = resources.getRawFdSync(CLIP);
      open = true;
      await current.load(file.fd, file.offset, file.length);
    } catch {
      finish();
    }
  }
}
