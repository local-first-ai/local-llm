// SPDX-License-Identifier: Apache-2.0
import { pasteboard } from '@kit.BasicServicesKit';
import { BurstChunk, ChatMessage } from '../model/ChatTypes';
import { ThinkingActivity } from './ThinkingActivity';
import { MarkdownReply } from './MarkdownReply';

@Component
export struct AssistantReply {
  @ObjectLink message: ChatMessage;
  @Prop zh: boolean;
  @Prop tint: boolean;
  @Prop speed: boolean;
  @Prop latest: boolean;
  @Prop retryEnabled: boolean;
  retry: () => void = () => {};
  @State private copied: boolean = false;
  private timer: number = -1;

  aboutToDisappear(): void {
    clearTimeout(this.timer);
  }

  private async copy(): Promise<void> {
    try {
      const data = pasteboard.createData(pasteboard.MIMETYPE_TEXT_PLAIN, this.message.plainText);
      const property = data.getProperty();
      property.shareOption = pasteboard.ShareOption.LOCALDEVICE;
      data.setProperty(property);
      await pasteboard.getSystemPasteboard().setData(data);
      this.copied = true;
      clearTimeout(this.timer);
      this.timer = setTimeout(() => { this.copied = false; }, 1800);
    } catch {
      this.getUIContext().getPromptAction().showToast({ message: this.zh ? '复制失败' : 'Could not copy the reply' });
    }
  }

  build() {
    Column({ space: 9 }) {
      if (this.message.streaming && !this.message.plainText.trim()) {
        ThinkingActivity({ message: this.message, zh: this.zh })
      } else if (this.message.thinkText.length > 0) {
        Row({ space: 4 }) {
          Text((this.zh ? '思考过程' : 'Reasoning') + (this.message.thinkingMs > 0 ?
            ' · ' + Math.max(1, Math.round(this.message.thinkingMs / 1000)) + (this.zh ? ' 秒' : 's') : ''))
            .fontSize(13).fontColor('#626F88')
          Image($r('app.media.ic_right')).width(14).height(14).fillColor('#74819A')
            .rotate({ angle: this.message.showThink ? 90 : 0 })
        }.height(30).onClick(() => { this.message.showThink = !this.message.showThink; })
        if (this.message.showThink) {
          Text(this.message.thinkText).fontSize(14).lineHeight(22).fontColor('#62708A')
            .padding({ left: 12 }).border({ width: { left: 2 }, color: '#DDE4F0' }).width('100%')
        }
      }
      if (this.message.plainText.trim().length > 0) {
        if (this.tint && this.message.chunks.length > 0) {
          Text() {
            ForEach(this.message.chunks, (c: BurstChunk) => {
              Span(c.text).fontSize(15).fontColor(c.isPld ? '#7C3AED' :
                (c.accepted >= 4 ? '#047857' : (c.accepted >= 2 ? '#0369A1' : '#1E293B')))
            }, (c: BurstChunk) => c.id.toString())
          }.lineHeight(23).width('100%')
        } else {
          MarkdownReply({ source: this.message.plainText })
        }
      } else if (!this.message.streaming) {
        Text(this.message.interrupted ? (this.zh ? '已停止回答' : 'Reply stopped') :
          (this.zh ? '没有生成回答，请重试。' : 'No answer this time. Try again.')).fontSize(14).fontColor('#64748B')
      }
      if (!this.message.streaming || this.speed) {
        Row({ space: 4 }) {
          if (!this.message.streaming && this.message.plainText.trim()) {
            Image(this.copied ? $r('app.media.ic_check') : $r('app.media.ic_copy'))
              .width(38).height(38).padding(10).fillColor(this.copied ? '#09865A' : '#69758B')
              .accessibilityText(this.zh ? '复制回答' : 'Copy response').onClick(() => { this.copy(); })
          }
          if (!this.message.streaming && this.latest) {
            Image($r('app.media.ic_retry')).width(38).height(38).padding(10).fillColor('#69758B')
              .enabled(this.retryEnabled).accessibilityText(this.zh ? '重新回答' : 'Regenerate').onClick(this.retry)
          }
          if (this.speed && this.message.tokS > 0) {
            Text(this.message.tokS.toFixed(1) + ' tok/s').fontSize(12).fontColor('#64748B')
          }
        }.margin({ left: -8 })
      }
    }
    .alignItems(HorizontalAlign.Start).width('100%')
  }
}
