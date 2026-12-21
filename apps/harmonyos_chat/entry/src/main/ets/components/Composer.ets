// SPDX-License-Identifier: Apache-2.0
import { common } from '@kit.AbilityKit';
import { Attachment, AttachmentError, pickAttachment } from '../services/Attachments';
import { Dictation } from '../services/Dictation';

@Component
export struct Composer {
  @Link draft: string;
  @Link attachment: Attachment | null;
  @Link busy: boolean;
  @Prop streaming: boolean;
  @Prop loading: boolean;
  @Prop zh: boolean;
  @Link language: string;
  @Link thinkingMode: string;
  @State private thinkingOpen: boolean = false;
  @Prop @Watch('reset') epoch: number;
  @StorageLink('chatBackground') @Watch('backgroundChanged') inBackground: boolean = false;
  onEditing: (active: boolean) => void = () => {};
  onSend: () => void = () => {};
  onStop: () => void = () => {};
  @State private recording: boolean = false;
  @State private importing: boolean = false;
  @State private expanded: boolean = false;
  @State private notice: string = '';
  private speech: Dictation = new Dictation();
  private operation: number = 0;

  private backgroundChanged(): void {
    if (this.inBackground) {
      this.speech.cancel();
    }
  }

  private reset(): void {
    this.thinkingOpen = false;
    this.operation++;
    this.speech.cancel();
    this.expanded = false;
    this.importing = false;
    this.busy = false;
    this.notice = '';
  }

  aboutToDisappear(): void {
    this.reset();
  }

  private async pick(): Promise<void> {
    const current = ++this.operation;
    this.busy = true;
    this.importing = true;
    this.notice = '';
    try {
      const item = await pickAttachment(this.getUIContext().getHostContext() as common.UIAbilityContext, this.zh);
      if (current === this.operation && item) {
        this.attachment = item;
        this.expanded = false;
      }
    } catch (error) {
      if (current === this.operation) {
        // Do not display platform errors containing provider URIs.
        this.notice = error instanceof AttachmentError ? error.message :
          (this.zh ? '无法打开本地文件。' : 'Could not open this local item.');
      }
    } finally {
      if (current === this.operation) {
        this.importing = false;
        this.busy = false;
      }
    }
  }

  private dictate(): void {
    if (this.recording) {
      this.speech.finish();
      return;
    }
    const base = this.draft.trimEnd();
    this.busy = true;
    this.recording = true;
    this.notice = this.zh ? '正在聆听…' : 'Listening…';
    this.speech.start(this.getUIContext().getHostContext() as common.UIAbilityContext, this.language,
      (text: string) => {
        this.draft = base ? base + ' ' + text : text;
      }, (message: string) => {
        this.recording = false;
        this.busy = false;
        this.notice = message;
      }, () => {
        this.recording = false;
        this.notice = this.zh ? '正在转写…' : 'Transcribing…';
      }, this.zh);
  }

  private canSend(): boolean {
    return !this.busy && !this.loading && this.draft.trim().length > 0;
  }

  private thinkingLabel(choice: string): string {
    if (choice === 'off') return this.zh ? '关闭' : 'Off';
    if (choice === 'full') return this.zh ? '深入' : 'Full';
    return this.zh ? '简短' : 'Brief';
  }

  @Builder
  private thinkingOption(choice: string, detail: string) {
    Button({ type: ButtonType.Normal }) {
      Row({ space: 8 }) {
        Column({ space: 3 }) {
          Text(this.thinkingLabel(choice)).fontSize(15).fontWeight(FontWeight.Medium)
            .fontColor(this.thinkingMode === choice ? '#304FCB' : '#1D2941')
          Text(detail).fontSize(13).fontColor('#596981')
        }.alignItems(HorizontalAlign.Start).layoutWeight(1)
        if (this.thinkingMode === choice) {
          Image($r('app.media.ic_check')).width(19).height(19).accessibilityLevel('no')
        }
      }.width('100%').padding({ left: 12, right: 12, top: 10, bottom: 10 })
    }
    .id('thinking-' + choice).width('100%').borderRadius(12)
    .backgroundColor(this.thinkingMode === choice ? '#EDF2FF' : Color.Transparent)
    .accessibilityText(this.thinkingLabel(choice) + '. ' + detail).accessibilitySelected(this.thinkingMode === choice)
    .onClick(() => {
      this.thinkingMode = choice;
      this.thinkingOpen = false;
    })
  }

  @Builder
  private thinkingChoices() {
    Column({ space: 2 }) {
      Text(this.zh ? '思考模式' : 'Thinking').fontSize(14).fontWeight(FontWeight.Medium)
        .fontColor('#596981').padding({ left: 12, top: 8, bottom: 6 })
      this.thinkingOption('brief', this.zh ? '稍作思考，快速回答' : 'Think briefly before answering')
      this.thinkingOption('full', this.zh ? '花更多时间解决复杂问题' : 'Take more time for harder tasks')
      this.thinkingOption('off', this.zh ? '直接回答' : 'Answer directly')
    }.alignItems(HorizontalAlign.Start).width('100%').padding(6)
  }

  @Builder
  private thinkingPicker() {
    Button({ type: ButtonType.Capsule }) {
      Row({ space: 5 }) {
        Image($r('app.media.ic_idea')).width(18).height(18)
          .fillColor(this.thinkingMode === 'off' ? '#52617B' : '#3455C5')
        Text(this.thinkingLabel(this.thinkingMode)).fontSize(14).fontWeight(FontWeight.Medium)
          .fontColor(this.thinkingMode === 'off' ? '#52617B' : '#3455C5')
        Image($r('app.media.ic_right')).width(14).height(14).rotate({ angle: this.thinkingOpen ? -90 : 90 })
      }
    }
    .height(40).padding({ left: 10, right: 10 }).id('thinkingMode')
    .backgroundColor(this.thinkingMode === 'off' ? '#F0F3F9' : '#EDF2FF')
    .accessibilityText((this.zh ? '思考模式，' : 'Thinking, ') + this.thinkingLabel(this.thinkingMode))
    .enabled(!this.busy && !this.streaming)
    .onClick(() => { this.thinkingOpen = !this.thinkingOpen; })
    .bindPopup(this.thinkingOpen, {
      builder: this.thinkingChoices,
      placement: Placement.Top,
      targetSpace: 8,
      width: 264,
      radius: 18,
      popupColor: Color.White,
      shadow: { radius: 24, offsetY: 4, color: '#2520396B' },
      enableArrow: false,
      autoCancel: true,
      focusable: true,
      onStateChange: (event) => { this.thinkingOpen = event.isVisible; }
    })
  }

  build() {
    Column({ space: 8 }) {
      if (this.attachment) {
        Column({ space: 6 }) {
          Row({ space: 8 }) {
            Image($r('app.media.ic_file')).width(20).height(20).fillColor('#4361DE')
            Text(this.attachment.name).fontSize(14).fontColor('#25314A').maxLines(1)
              .textOverflow({ overflow: TextOverflow.Ellipsis }).layoutWeight(1)
            Text(this.expanded ? (this.zh ? '收起' : 'Hide') : (this.zh ? '预览' : 'Preview'))
              .fontColor('#375BD9').fontSize(13).padding(6).onClick(() => { this.expanded = !this.expanded; })
            Image($r('app.media.ic_close')).width(34).height(34).padding(8)
              .accessibilityText(this.zh ? '移除附件' : 'Remove attachment').enabled(!this.busy && !this.streaming)
              .onClick(() => { this.attachment = null; this.notice = ''; })
          }
          Text(this.zh ? this.attachment.noteZh : this.attachment.note)
            .fontSize(12).fontColor('#52617A').width('100%')
          if (this.expanded) {
            Scroll() {
              Text(this.attachment.text.slice(0, 4000) + (this.attachment.text.length > 4000 ? '…' : ''))
                .fontColor('#394661').fontSize(14).width('100%')
            }.constraintSize({ maxHeight: 88 }).width('100%')
          }
        }.padding(8).backgroundColor('#F3F6FB').borderRadius(14).width('100%')
      }
      if (this.notice || this.importing) {
        Text(this.importing ? (this.zh ? '正在读取…' : 'Reading on this device…') : this.notice)
          .fontSize(13).fontColor('#3958A9').width('100%').padding({ left: 8 })
      }
      Column({ space: 4 }) {
        TextArea({ text: this.draft, placeholder: this.attachment ? (this.zh ? '询问附件内容' : 'Ask about this file') :
          (this.zh ? '给奶包发消息' : 'Message naibao') })
          .width('100%').maxLines(5).constraintSize({ minHeight: 40, maxHeight: 120 })
          .padding({ left: 10, right: 4, top: 9, bottom: 8 }).fontSize(16)
          .fontColor('#171F32').placeholderColor('#778197').backgroundColor(Color.Transparent)
          .enabled(!this.busy || this.importing).id('message')
          .onEditChange(this.onEditing)
          .onTouch((event: TouchEvent) => { event.stopPropagation(); })
          .onChange((value: string) => { this.draft = value; })
        Row({ space: 6 }) {
          Button({ type: ButtonType.Circle }) {
            Image($r('app.media.ic_clip')).width(23).height(23)
          }
          .backgroundColor('#F0F3F9').width(40).height(40).enabled(!this.busy && !this.streaming)
          .accessibilityText(this.zh ? '添加文件' : 'Attach a file')
          .id('attachments').onClick(() => { this.pick(); })
          this.thinkingPicker()
          Blank()
          if (this.recording) {
            Button(this.zh ? '完成' : 'Done').height(40).fontSize(14).backgroundColor('#375BDD')
              .onClick(() => { this.dictate(); })
          } else if (this.streaming) {
            Button({ type: ButtonType.Circle }) {
              Row().width(14).height(14).backgroundColor(Color.White).borderRadius(3)
            }.width(40).height(40).backgroundColor('#182239').id('stop')
            .accessibilityText(this.zh ? '停止生成' : 'Stop').onClick(this.onStop)
          } else {
            Button({ type: ButtonType.Circle }) {
              Image($r('app.media.ic_mic')).width(23).height(23)
            }.width(40).height(40).backgroundColor(Color.Transparent).enabled(!this.busy).id('mic')
            .accessibilityText(this.zh ? '语音输入' : 'Dictate').onClick(() => { this.dictate(); })
            Button({ type: ButtonType.Circle }) {
              Image($r('app.media.ic_send')).width(24).height(24).objectFit(ImageFit.Contain)
            }.width(40).height(40).padding(0)
            .backgroundColor(this.canSend() ? '#385CEC' : '#8796B1')
            .id('send').accessibilityText(this.zh ? '发送' : 'Send')
            .enabled(this.canSend())
            .onClick(() => {
              this.notice = '';
              this.expanded = false;
              this.onSend();
            })
          }
        }.width('100%')
      }.width('100%')
      .padding(8).backgroundColor(Color.White).borderRadius(28)
      .border({ width: 1, color: '#DFE4EF' }).shadow({ radius: 16, color: '#10142A60', offsetY: 3 })
    }.width('100%').padding({ left: 14, right: 14, top: 8, bottom: 14 }).backgroundColor(Color.White)
  }
}
