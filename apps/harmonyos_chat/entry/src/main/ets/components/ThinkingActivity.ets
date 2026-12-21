// SPDX-License-Identifier: Apache-2.0
import { ChatMessage } from '../model/ChatTypes';
import { activityPreview } from '../services/ReplyProgress';

// This component exists only while waiting for the first visible answer.
// Elapsed time continues during a slow prefill. The bar advances on model
// events only and shows the budget used, never a predicted completion time.
@Component
export struct ThinkingActivity {
  @ObjectLink message: ChatMessage;
  @Prop zh: boolean;
  @State private seconds: number = 0;
  private clock: number = -1;

  private tick(): void {
    this.seconds = Math.max(0, Math.floor((Date.now() - this.message.startedAt) / 1000));
  }

  aboutToAppear(): void {
    this.tick();
    this.clock = setInterval(() => { this.tick(); }, 1000);
  }

  aboutToDisappear(): void {
    clearInterval(this.clock);
    this.clock = -1;
  }

  build() {
    Column({ space: 7 }) {
      Row({ space: 7 }) {
        LoadingProgress().width(17).height(17).color('#4565E5')
        Text(this.message.thinkingLimit > 0 ? (this.zh ? '正在思考' : 'Thinking') :
          (this.zh ? '正在阅读' : 'Reading')).fontColor('#405AC2').fontSize(14).fontWeight(FontWeight.Medium)
        Text(this.seconds.toString() + (this.zh ? ' 秒' : 's')).fontSize(13).fontColor('#69768E').id('elapsed')
      }
      if (this.message.thinkingLimit > 0) {
        Progress({ value: Math.min(this.message.thinkingUsed, this.message.thinkingLimit),
          total: this.message.thinkingLimit, type: ProgressType.Linear })
          .style({ strokeWidth: 3 }).color('#7089ED').backgroundColor('#EAF0FC').width('100%')
        if (this.message.thinkText.trim()) {
          Text(activityPreview(this.message.thinkText)).fontColor('#606F8A').fontSize(13)
            .lineHeight(20).maxLines(2).width('100%').id('thinkingPreview')
            .textOverflow({ overflow: TextOverflow.Ellipsis }).ellipsisMode(EllipsisMode.START)
        }
      } else if (this.message.readingPercent > 0) {
        Progress({ value: this.message.readingPercent, total: 100, type: ProgressType.Linear })
          .style({ strokeWidth: 3 }).color('#7089ED').backgroundColor('#EAF0FC').width('100%')
      }
    }.alignItems(HorizontalAlign.Start).width('100%').padding(13).borderRadius(16)
    .backgroundColor('#F6F8FD').id('activity')
  }
}
