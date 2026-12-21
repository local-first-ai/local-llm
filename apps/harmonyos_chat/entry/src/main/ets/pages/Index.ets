// SPDX-License-Identifier: Apache-2.0
import { KeyboardAvoidMode, window } from '@kit.ArkUI';
import { bannerText, languageLabel, useChinese } from '../services/AppLanguage';
import { FrogLaugh } from '../services/FrogLaugh';
import { ChatEngine } from '../services/ChatEngine';
import { Composer } from '../components/Composer';
import { AssistantReply } from '../components/AssistantReply';
import { Attachment } from '../services/Attachments';
import { BurstChunk, ChatMessage, CompareResult, MODE_OPTIONS, ModeOption, NapiEvent } from '../model/ChatTypes';

// Preferences persist. Chat data stays in memory.
PersistentStorage.persistProp<string>('displayLanguage', 'system');
PersistentStorage.persistProp<string>('thinkingMode', 'brief');

class Session {
  id: number;
  messages: ChatMessage[];
  draft: string;
  attachment: Attachment | null;

  constructor(id: number, messages: ChatMessage[], draft: string, attachment: Attachment | null) {
    this.id = id;
    this.messages = messages;
    this.draft = draft;
    this.attachment = attachment;
  }

  title(): string {
    return (this.messages.length ? this.messages[0].plainText : this.draft.trim() || this.attachment?.name || '').slice(0, 60);
  }
}

@Entry
@Component
struct Index {
  @StorageLink('appFilesDir') appFilesDir: string = '';
  @StorageLink('chatBackground') @Watch('refreshDisplay') inBackground: boolean = false;
  @State @Watch('refreshDisplay') isStreaming: boolean = false;
  @State messages: ChatMessage[] = [];
  @State inputText: string = '';
  @State attachment: Attachment | null = null;
  @State @Watch('refreshDisplay') composerBusy: boolean = false;
  @State chatEpoch: number = 0;
  @StorageLink('thinkingMode') thinkingMode: string = 'brief';
  @StorageLink('displayLanguage') @Watch('refreshLanguage') displayLanguage: string = 'system';
  @StorageProp('systemLanguage') @Watch('refreshLanguage') systemLanguage: string = 'en';
  @State zh: boolean = false;
  @State language: string = 'zh-CN';
  @State sessions: Session[] = [];
  @State drawer: boolean = false;
  @State languageMenuOpen: boolean = false;
  @State advanced: boolean = false;
  @State showSpeed: boolean = false;
  @State selectedModeIdx: number = 0;
  @State raceMode: boolean = false;
  @State burstTint: boolean = false;
  @State engineLoaded: boolean = false;
  @State engineLoading: boolean = false;
  @State contextSize: number = 2048;
  @State statusBanner: string = '';
  @State follow: boolean = true;
  @State liveTokS: number = 0;
  @State liveTtftMs: number = 0;
  @State latest: number = -1;
  @State laughingAt: string = '';
  private laugh: FrogLaugh = new FrogLaugh();
  private chatWindow: window.Window | null = null;
  private visible: boolean = false;
  private editing: boolean = false;
  private engine: ChatEngine = new ChatEngine();
  private listScroller: Scroller = new Scroller();
  private nextMsgId: number = 1;
  private nextChunkId: number = 1;
  private nextSession: number = 1;
  private activeMsgIdx: number = -1;
  private scrollTimer: number = -1;

  private refreshLanguage(): void {
    this.zh = useChinese(this.displayLanguage, this.systemLanguage);
  }

  private playLaugh(id: string): void {
    if (!this.visible || this.inBackground || this.composerBusy) return;
    const context = this.getUIContext().getHostContext();
    if (context) this.laugh.start(context.resourceManager, (active: boolean) => {
      this.laughingAt = active ? id : '';
    });
  }

  private refreshDisplay(): void {
    if (!this.visible || this.inBackground || this.composerBusy) this.laugh.stop();
    if (this.chatWindow) {
      this.chatWindow.setWindowKeepScreenOn(this.visible && !this.inBackground && this.isStreaming).catch(() => {});
    }
  }

  aboutToAppear(): void {
    this.visible = true;
    this.refreshLanguage();
    this.language = useChinese('system', this.systemLanguage) ? 'zh-CN' : 'en-US';
    this.getUIContext().setKeyboardAvoidMode(KeyboardAvoidMode.RESIZE);
    const context = this.getUIContext().getHostContext();
    if (context) {
      window.getLastWindow(context).then((current: window.Window) => {
        if (this.visible) {
          this.chatWindow = current;
          this.refreshDisplay();
        }
      }).catch(() => {});
    }
    this.startChat();
  }

  aboutToDisappear(): void {
    this.visible = false;
    this.refreshDisplay();
    this.chatWindow = null;
    if (this.isStreaming) this.engine.stop();
    clearTimeout(this.scrollTimer);
    this.scrollTimer = -1;
  }

  onBackPress(): boolean {
    if (this.languageMenuOpen) {
      this.languageMenuOpen = false;
      return true;
    }
    if (this.drawer) {
      this.drawer = false;
      return true;
    }
    return false;
  }

  private startChat(): void {
    if (this.engineLoaded || this.engineLoading) return;
    this.engineLoading = true;
    this.statusBanner = '';
    try {
      const dir = (this.appFilesDir || '/data/storage/el2/base/haps/entry/files') + '/q4-assets';
      const assets = this.engine.checkAssets(dir);
      if (!assets.ready) {
        this.engineLoading = false;
        this.statusBanner = 'missing';
        return;
      }
      const started = this.engine.load(dir, assets.context === 32768 ? 5.6 : 6.3, (json: string) => {
        this.receive(json);
      });
      if (!started) this.loadFailed();
    } catch {
      this.loadFailed();
    }
  }

  private loadFailed(): void {
    this.engineLoading = false;
    this.statusBanner = 'load';
  }

  private switchChat(target: Session | null): void {
    if (this.isStreaming || this.composerBusy) return;
    let others = this.sessions.filter((s: Session) => s.id !== target?.id);
    if (this.messages.length || this.inputText.trim() || this.attachment) {
      others = [new Session(this.nextSession++, this.messages.slice(), this.inputText, this.attachment), ...others];
    }
    this.sessions = others.slice(0, 10);
    this.chatEpoch++;
    this.messages = target ? target.messages : [];
    this.inputText = target ? target.draft : '';
    this.attachment = target ? target.attachment : null;
    this.activeMsgIdx = this.messages.length - 1;
    this.latest = this.activeMsgIdx < 0 ? -1 : this.messages[this.activeMsgIdx].id;
    this.drawer = false;
    this.follow = true;
    if (this.engineLoaded) this.statusBanner = '';
    this.scrollToBottom();
  }

  private send(retry: boolean = false): void {
    if (!this.engineLoaded || this.composerBusy || this.isStreaming) return;
    const previous = this.messages;
    if (retry && (previous.length < 2 || previous[previous.length - 2].sourceId !== (this.attachment?.importId ?? 0))) {
      this.statusBanner = 'attachment';
      return;
    }
    const prompt = retry ? previous[previous.length - 2].plainText : this.inputText.trim();
    if (!prompt) return;
    const compare = this.raceMode && !retry && !this.attachment;
    const mode = MODE_OPTIONS[this.selectedModeIdx];
    const question = new ChatMessage(this.nextMsgId++, 'user', prompt);
    question.sourceId = this.attachment?.importId ?? 0;
    question.sourceName = this.attachment?.name ?? '';
    const reply = new ChatMessage(this.nextMsgId++, compare ? 'compare' : 'assistant', '', mode.label);
    reply.streaming = true;
    if (compare) {
      const cmp = new CompareResult();
      cmp.prompt = prompt;
      cmp.fastModeLabel = mode.mode === 'ar' ? MODE_OPTIONS[0].label : mode.label;
      reply.compare = cmp;
    }
    this.getUIContext().getFocusController().clearFocus();
    this.messages = [...(retry ? previous.slice(0, -2) : previous.slice(-78)), question, reply];
    this.activeMsgIdx = this.messages.length - 1;
    this.latest = reply.id;
    this.isStreaming = true;
    this.follow = true;
    this.liveTokS = 0;
    this.liveTtftMs = 0;
    this.statusBanner = '';
    const epoch = ++this.chatEpoch;
    const receive = (json: string): void => {
      if (epoch === this.chatEpoch) this.receive(json);
    };
    const limit = this.contextSize === 32768 ? 4096 : 192;
    const started = compare ? this.engine.compare(prompt, mode, limit, this.thinkingMode, receive) :
      this.engine.generate(this.messages, mode, limit, this.attachment?.text ?? '', this.thinkingMode, receive);
    if (!started) {
      this.isStreaming = false;
      this.messages = previous;
      this.activeMsgIdx = previous.length - 1;
      this.latest = previous.length ? previous[previous.length - 1].id : -1;
      this.statusBanner = 'busy';
      return;
    }
    if (!retry) this.inputText = '';
    this.scrollToBottom();
  }

  private receive(json: string): void {
    let ev: NapiEvent;
    try {
      ev = JSON.parse(json) as NapiEvent;
    } catch {
      return;
    }
    if (ev.event === 'loading') return;
    if (ev.event === 'loaded') {
      this.engineLoaded = true;
      this.engineLoading = false;
      this.contextSize = ev.context ?? 2048;
      this.statusBanner = '';
      return;
    }
    if (ev.event === 'error' && this.engineLoading) {
      this.loadFailed();
      return;
    }
    if (this.activeMsgIdx < 0 || !this.isStreaming) return;
    const msg = this.messages[this.activeMsgIdx];
    if (ev.event === 'error') {
      this.isStreaming = false;
      msg.streaming = false;
      msg.interrupted = true;
      this.statusBanner = ev.message?.startsWith('Shorten') ? 'shorten' : 'reply';
      return;
    }
    if (ev.event === 'prefill_progress') {
      const percent = Math.floor(100 * (ev.processed ?? 0) / Math.max(1, ev.prompt_tokens ?? 1));
      msg.readingPercent = percent;
      return;
    }
    this.statusBanner = '';
    if (ev.event === 'prefill') this.liveTtftMs = ev.prefill_ms ?? 0;
    if (ev.event === 'step' || ev.event === 'done') this.liveTokS = ev.cum_tok_s ?? ev.tok_s ?? this.liveTokS;
    if (msg.compare !== null) {
      const active = msg.clone();
      this.applyCompareEvent(active, ev);
      this.messages[this.activeMsgIdx] = active;
    } else {
      if (ev.event === 'prefill') {
        msg.thinkingLimit = ev.thinking_limit ?? 0;
        msg.thinkingUsed = 1;
        msg.startedAt = Date.now();
      } else if (ev.event === 'step' && !msg.plainText.trim()) {
        msg.thinkingUsed += ev.accepted ?? 0;
      }
      if (ev.think) msg.thinkText += ev.think;
      if ((ev.text?.trim() || ev.event === 'done') && !msg.plainText.trim() && msg.thinkText) {
        msg.thinkingMs = Date.now() - msg.startedAt;
      }
      if (ev.text) {
        msg.plainText += ev.text;
        if (this.burstTint) {
          msg.chunks = [...msg.chunks, new BurstChunk(this.nextChunkId++, ev.text, ev.accepted ?? 1, ev.pld === 1)];
        }
      }
      msg.tokS = this.liveTokS;
      if (ev.event === 'done') {
        msg.streaming = false;
        msg.interrupted = ev.aborted === true;
        this.isStreaming = false;
      }
    }
    this.scrollToBottom();
  }

  private scrollToBottom(): void {
    if (!this.follow || this.scrollTimer !== -1) return;
    this.scrollTimer = setTimeout(() => {
      this.scrollTimer = -1;
      if (this.follow && this.messages.length) this.listScroller.scrollEdge(Edge.Bottom);
    }, 64);
  }

  private applyCompareEvent(msg: ChatMessage, ev: NapiEvent): void {
    const cmp: CompareResult | null = msg.compare;
    if (cmp === null) {
      return;
    }
    const side: string = ev.side !== undefined ? ev.side : 'fast';

    if (ev.event === 'prefill') {
      cmp.activeSide = side;
      if (ev.text !== undefined && ev.text.length > 0) {
        if (side === 'fast') {
          cmp.fastText += ev.text;
        } else {
          cmp.arText += ev.text;
        }
      }
      return;
    }
    if (ev.event === 'step') {
      cmp.activeSide = side;
      const acc: number = ev.accepted !== undefined ? ev.accepted : 1;
      const cumTps: number = ev.cum_tok_s !== undefined ? ev.cum_tok_s : 0;
      const avgAl: number = ev.avg_al !== undefined ? ev.avg_al : 1.0;
      const l1: number = ev.l1_pct !== undefined ? ev.l1_pct : 0;
      const ufs: number = ev.ufs !== undefined ? ev.ufs : 0;

      const txt: string = ev.text !== undefined ? ev.text : '';
      if (side === 'fast') {
        cmp.fastText += txt;
        cmp.fastTokS = cumTps;
        cmp.fastAvgAl = avgAl;
        cmp.fastTokens += acc;
        cmp.fastL1Pct = l1;
        cmp.fastUfs = ufs;
      } else {
        cmp.arText += txt;
        cmp.arTokS = cumTps;
        cmp.arTokens += acc;
        cmp.arL1Pct = l1;
        cmp.arUfs = ufs;
      }
      return;
    }
    if (ev.event === 'done') {
      if (side === 'fast') {
        cmp.fastTokS = ev.tok_s !== undefined ? ev.tok_s : cmp.fastTokS;
        cmp.fastAvgAl = ev.avg_al !== undefined ? ev.avg_al : cmp.fastAvgAl;
        cmp.fastTokens = ev.gen_tokens !== undefined ? ev.gen_tokens : cmp.fastTokens;
        cmp.fastDecodeMs = ev.decode_ms !== undefined ? ev.decode_ms : 0;
        cmp.fastL1Pct = ev.l1_pct !== undefined ? ev.l1_pct : cmp.fastL1Pct;
        cmp.fastUfs = ev.ufs !== undefined ? ev.ufs : cmp.fastUfs;
        if (ev.aborted === true) {
          msg.streaming = false;
          this.isStreaming = false;
        }
      } else {
        cmp.arTokS = ev.tok_s !== undefined ? ev.tok_s : cmp.arTokS;
        cmp.arTokens = ev.gen_tokens !== undefined ? ev.gen_tokens : cmp.arTokens;
        cmp.arDecodeMs = ev.decode_ms !== undefined ? ev.decode_ms : 0;
        cmp.arL1Pct = ev.l1_pct !== undefined ? ev.l1_pct : cmp.arL1Pct;
        cmp.arUfs = ev.ufs !== undefined ? ev.ufs : cmp.arUfs;
        if (ev.aborted === true) {
          msg.streaming = false;
          this.isStreaming = false;
        }
      }
      return;
    }
    if (ev.event === 'compare_done') {
      cmp.fastTokS = ev.fast_tok_s !== undefined ? ev.fast_tok_s : cmp.fastTokS;
      cmp.arTokS = ev.ar_tok_s !== undefined ? ev.ar_tok_s : cmp.arTokS;
      cmp.speedup = ev.speedup !== undefined ? ev.speedup : 1.0;
      cmp.fastAvgAl = ev.fast_al !== undefined ? ev.fast_al : cmp.fastAvgAl;
      cmp.exactMatch = ev.exact_match === true;
      cmp.finished = true;
      msg.streaming = false;
      this.isStreaming = false;
    }
  }

  @Builder
  private buildModeBar() {
    Scroll() {
      Row({ space: 6 }) {
        ForEach(MODE_OPTIONS, (opt: ModeOption, idx: number) => {
          Text(opt.label)
            .fontSize(11)
            .fontWeight(this.selectedModeIdx === idx ? FontWeight.Bold : FontWeight.Medium)
            .fontColor(this.selectedModeIdx === idx ? '#0B0F1A' : '#CBD5E1')
            .backgroundColor(this.selectedModeIdx === idx ? '#22D3EE' : '#1E293B')
            .padding({ left: 10, right: 10, top: 6, bottom: 6 })
            .borderRadius(14)
            .onClick(() => {
              if (!this.isStreaming) {
                this.selectedModeIdx = idx;
              }
            })
        }, (opt: ModeOption) => opt.id)

        Text(this.raceMode ? '⚡ Speed Race: ON' : '⚡ Speed Race')
          .fontSize(11)
          .fontWeight(FontWeight.Bold)
          .fontColor(this.raceMode ? '#0B0F1A' : '#F59E0B')
          .backgroundColor(this.raceMode ? '#F59E0B' : '#292524')
          .border({ width: 1, color: '#F59E0B' })
          .padding({ left: 10, right: 10, top: 5, bottom: 5 })
          .borderRadius(14)
          .onClick(() => {
            if (!this.isStreaming) {
              this.raceMode = !this.raceMode;
            }
          })

        Text(this.burstTint ? 'Tint: ON' : 'Tint: OFF')
          .fontSize(11)
          .fontColor(this.burstTint ? '#6EE7B7' : '#94A3B8')
          .backgroundColor('#1E293B')
          .padding({ left: 9, right: 9, top: 6, bottom: 6 })
          .borderRadius(14)
          .onClick(() => {
            if (!this.isStreaming) { this.burstTint = !this.burstTint; }
          })
      }
      .padding({ left: 12, right: 12, top: 7, bottom: 7 })
    }
    .scrollable(ScrollDirection.Horizontal)
    .scrollBar(BarState.Off)
    .width('100%')
    .backgroundColor('#FFFFFF')
  }

  @Builder
  private buildCompareCard(msg: ChatMessage) {
    if (msg.compare !== null) {
      Column({ space: 8 }) {
        Row() {
          Text(`⚡ Speed Race: ${msg.compare.fastModeLabel} vs AR-B1`)
            .fontSize(12)
            .fontWeight(FontWeight.Bold)
            .fontColor('#F59E0B')
          Blank()
          if (msg.compare.finished) {
            Text(`${msg.compare.speedup.toFixed(2)}x Faster`)
              .fontSize(12)
              .fontWeight(FontWeight.Bold)
              .fontColor('#0B0F1A')
              .backgroundColor('#10B981')
              .padding({ left: 8, right: 8, top: 3, bottom: 3 })
              .borderRadius(10)
          } else {
            Text(msg.compare.activeSide === 'fast' ? 'Running Fast...' : 'Running AR-B1...')
              .fontSize(11)
              .fontColor('#22D3EE')
          }
        }
        .width('100%')

        // Fast speculative bar
        Column({ space: 3 }) {
          Row() {
            Text(`${msg.compare.fastModeLabel}`)
              .fontSize(11)
              .fontWeight(FontWeight.Bold)
              .fontColor('#10B981')
            Blank()
            Text(`${msg.compare.fastTokS.toFixed(2)} tok/s · AL ${msg.compare.fastAvgAl.toFixed(2)} · L1 ${msg.compare.fastL1Pct.toFixed(0)}%`)
              .fontSize(11)
              .fontColor('#A7F3D0')
          }
          .width('100%')
          Stack({ alignContent: Alignment.Start }) {
            Row().width('100%').height(8).backgroundColor('#1E293B').borderRadius(4)
            Row()
              .width(`${Math.min(100, Math.round((msg.compare.fastTokS / 26.0) * 100))}%`)
              .height(8)
              .backgroundColor('#10B981')
              .borderRadius(4)
          }
          .width('100%')
        }

        // AR-B1 baseline bar
        Column({ space: 3 }) {
          Row() {
            Text('AR-B1 Baseline (1 tok/step)')
              .fontSize(11)
              .fontWeight(FontWeight.Bold)
              .fontColor('#F59E0B')
            Blank()
            Text(msg.compare.arTokS > 0
              ? `${msg.compare.arTokS.toFixed(2)} tok/s · AL 1.00 · L1 ${msg.compare.arL1Pct.toFixed(0)}%`
              : 'Waiting for Pass 2...')
              .fontSize(11)
              .fontColor('#FDE68A')
          }
          .width('100%')
          Stack({ alignContent: Alignment.Start }) {
            Row().width('100%').height(8).backgroundColor('#1E293B').borderRadius(4)
            Row()
              .width(`${Math.min(100, Math.round((msg.compare.arTokS / 26.0) * 100))}%`)
              .height(8)
              .backgroundColor('#F59E0B')
              .borderRadius(4)
          }
          .width('100%')
        }

        if (msg.compare.finished) {
          Row({ space: 8 }) {
            Text(msg.compare.exactMatch ? '✓ 100% Bit-Exact Token Match (Lossless)' : 'Speculative Parity Checked')
              .fontSize(11)
              .fontWeight(FontWeight.Medium)
              .fontColor(msg.compare.exactMatch ? '#6EE7B7' : '#94A3B8')
            Blank()
            Text(`UFS ${msg.compare.fastUfs} vs ${msg.compare.arUfs}`)
              .fontSize(10)
              .fontColor('#94A3B8')
          }
          .width('100%')
          .padding({ top: 2 })
        }

        if (msg.compare.fastText.length > 0) {
          Divider().color('#1E293B')
          Text(msg.compare.fastText)
            .fontSize(13)
            .lineHeight(20)
            .fontColor('#E2E8F0')
            .width('100%')
        }
      }
      .width('96%')
      .padding(12)
      .backgroundColor('#131B2E')
      .border({ width: 1, color: '#334155' })
      .borderRadius(14)
    }
  }

  @Builder
  private header() {
    Row() {
      Button({ type: ButtonType.Circle }) {
        Image($r('app.media.ic_menu')).width(24).height(24)
      }.id('menu').width(44).height(44).backgroundColor(Color.Transparent)
      .accessibilityText(this.zh ? '对话和设置' : 'Chats and settings')
      .onClick(() => {
        this.getUIContext().getFocusController().clearFocus();
        this.drawer = true;
      })
      Blank()
      Column({ space: 2 }) {
        Text(this.zh ? '奶包' : 'naibao').fontSize(17).fontWeight(FontWeight.Bold).fontColor('#171F32')
        Row({ space: 5 }) {
          if (this.engineLoading) {
            LoadingProgress().color('#4768EA').width(12).height(12)
          } else {
            Circle().width(6).height(6).fill(this.engineLoaded ? '#16A67B' : '#C68624')
          }
          Text(this.engineLoading ? (this.zh ? '准备中…' : 'Getting ready…') :
            (this.engineLoaded ? (this.zh ? '本地运行' : 'On device') : (this.zh ? '暂不可用' : 'Unavailable')))
            .fontSize(11).fontColor('#67758C').id('status')
        }
      }
      Blank()
      Button({ type: ButtonType.Circle }) {
        Image($r('app.media.ic_new_chat')).width(23).height(23)
      }.id('newChat').width(44).height(44).backgroundColor(Color.Transparent)
      .accessibilityText(this.zh ? '新对话' : 'New chat')
      .enabled(!this.isStreaming && !this.composerBusy).onClick(() => { this.switchChat(null); })
    }.padding({ left: 10, right: 10 }).height(60).width('100%')
  }

  @Builder
  private suggestion(icon: Resource, accent: string, tint: string, label: () => string, prompt: () => string) {
    Row({ space: 12 }) {
      Image(icon).width(34).height(34).padding(7).fillColor(accent).backgroundColor(tint).borderRadius(11)
      Text(label()).fontSize(15).fontColor('#273149').layoutWeight(1)
      Image($r('app.media.ic_arrow')).width(17).height(17).fillColor('#8390A8')
    }.height(58).width('100%').padding({ left: 12, right: 16 })
    .borderRadius(18).backgroundColor('#F7F9FD').accessibilityGroup(true)
    .onClick(() => {
      if (!this.composerBusy && !this.inputText.trim()) {
        this.inputText = prompt();
      }
    })
  }

  @Builder
  private frog(id: string, size: number) {
    Stack() {
      Image($r('app.media.naibao_front')).width(size).height(size)
      if (this.laughingAt === id) {
        Image($rawfile('naiwa_laugh.gif')).width(size).height(size).hitTestBehavior(HitTestMode.None)
      }
    }.width(size).height(size).clip(true).backgroundColor('#DBEFFF').borderRadius(size / 3)
      .margin({ bottom: id === 'welcomeFrog' ? 17 : 0 })
      .id(id).accessibilityText(this.zh ? '让奶蛙捧腹大笑' : 'Make the frog laugh')
      .enabled(!this.composerBusy).onClick(() => { this.playLaugh(id); })
      .onDisAppear(() => { if (this.laughingAt === id) this.laugh.stop(); })
  }

  @Builder
  private welcome() {
    Column() {
      Blank()
      this.frog('welcomeFrog', 72)
      Text(this.attachment ? (this.zh ? '想了解文件里的什么内容？' : 'Ask about your file') :
        (this.zh ? '今天想聊点什么？' : 'How can I help?'))
        .fontSize(27).fontWeight(FontWeight.Bold).fontColor('#161E32').textAlign(TextAlign.Center)
      Row({ space: 5 }) {
        Image($r('app.media.ic_shield')).width(15).height(15).fillColor('#738099')
        Text(this.zh ? '对话仅在这台设备上处理' : 'Your chats stay on this device')
          .fontSize(13).fontColor('#69768E')
      }.margin({ top: 10 })
      if (!this.inputText.trim() && !this.composerBusy) {
        Column({ space: 10 }) {
          if (this.attachment) {
            this.suggestion($r('app.media.ic_file'), '#415FDE', '#E7EDFF',
              () => this.zh ? '总结文件' : 'Summarize this file',
              () => this.zh ? '请用简洁的要点概括这份文件。' : 'Summarize the key points of this file.')
            this.suggestion($r('app.media.ic_idea'), '#AD650E', '#FFF1D6',
              () => this.zh ? '提取待办事项' : 'Find action items',
              () => this.zh ? '请从文件中提取待办事项和截止日期。' : 'List the action items and deadlines in this file.')
          } else {
            this.suggestion($r('app.media.ic_travel'), '#385EE3', '#E5EDFF',
              () => this.zh ? '规划一次旅行' : 'Plan a trip',
              () => this.zh ? '帮我规划一次旅行，先问我目的地、时间和预算。' :
              'Help me plan a trip. Ask me about my destination, dates and budget first.')
            this.suggestion($r('app.media.ic_pen'), '#8353D7', '#EEE7FF',
              () => this.zh ? '帮我润色文字' : 'Improve my writing',
              () => this.zh ? '请帮我润色下面这段文字，保留原意：' : 'Make this clearer while keeping my tone: ')
            this.suggestion($r('app.media.ic_idea'), '#AB6613', '#FFF0D6',
              () => this.zh ? '用简单的话解释' : 'Explain something simply',
              () => this.zh ? '请用简单的语言和一个生活中的例子解释：' : 'Explain this with a simple everyday example: ')
          }
        }.width('100%').constraintSize({ maxWidth: 410 }).margin({ top: 32 })
      }
      Blank()
    }.width('100%').padding({ left: 26, right: 26 }).layoutWeight(1).clip(true)
  }

  @Builder
  private conversation() {
    Stack({ alignContent: Alignment.Bottom }) {
      List({ space: 20, scroller: this.listScroller }) {
        ForEach(this.messages, (msg: ChatMessage) => {
          ListItem() {
            if (msg.role === 'user') {
              Row() {
                Blank()
                Column({ space: 5 }) {
                  if (msg.sourceName) {
                    Text(msg.sourceName).fontSize(13).fontColor('#425B96').maxLines(1)
                      .textOverflow({ overflow: TextOverflow.Ellipsis })
                  }
                  Text(msg.plainText).fontSize(16).lineHeight(24).fontColor('#162645')
                    .copyOption(CopyOptions.InApp)
                }.alignItems(HorizontalAlign.Start).constraintSize({ maxWidth: '85%' })
                .padding({ left: 15, right: 15, top: 10, bottom: 10 }).backgroundColor('#EDF2FF')
                .borderRadius({ topLeft: 21, topRight: 21, bottomLeft: 21, bottomRight: 6 })
              }.width('100%')
            } else if (msg.role === 'compare') {
              this.buildCompareCard(msg)
            } else {
              AssistantReply({ message: msg, zh: this.zh, speed: this.showSpeed, tint: this.burstTint,
                latest: msg.id === this.latest, retryEnabled: !this.composerBusy && !this.isStreaming,
                retry: () => { if (msg.id === this.latest) this.send(true); } })
            }
          }
        }, (msg: ChatMessage) => msg.compare ?
          msg.id + '_' + msg.compare.fastTokens + '_' + msg.compare.arTokens + '_' + msg.streaming :
          msg.id.toString())
      }.width('100%').height('100%').padding({ left: 19, right: 19, top: 14, bottom: 8 })
      .onScrollFrameBegin((delta: number, state: ScrollState) => {
        if (state === ScrollState.Scroll && delta < -1) this.follow = false;
        return { offsetRemain: delta };
      })
      .onReachEnd(() => { this.follow = true; })
      if (!this.follow) {
        Button({ type: ButtonType.Circle }) {
          Image($r('app.media.ic_down')).width(20).height(20)
        }.width(38).height(38).backgroundColor(Color.White).margin({ bottom: 12 })
        .shadow({ radius: 8, color: '#2722345C', offsetY: 2 }).accessibilityText(this.zh ? '回到底部' : 'Jump to latest')
        .onClick(() => { this.follow = true; this.scrollToBottom(); })
      }
    }.layoutWeight(1).width('100%')
  }

  @Builder
  private languageOption(choice: string) {
    Button({ type: ButtonType.Normal }) {
      Row({ space: 10 }) {
        Text(languageLabel(choice, this.zh)).fontSize(15).layoutWeight(1)
          .fontWeight(this.displayLanguage === choice ? FontWeight.Medium : FontWeight.Regular)
          .fontColor(this.displayLanguage === choice ? '#304FCB' : '#1D2941')
        if (this.displayLanguage === choice) {
          Image($r('app.media.ic_check')).width(19).height(19)
            .accessibilityLevel('no').id('selectedLanguage')
        }
      }.width('100%').padding({ left: 14, right: 12, top: 10, bottom: 10 })
    }
    .id('language-' + choice).width('100%').constraintSize({ minHeight: 48 }).borderRadius(12)
    .backgroundColor(this.displayLanguage === choice ? '#EDF2FF' : Color.Transparent)
    .accessibilityText(languageLabel(choice, this.zh)).accessibilitySelected(this.displayLanguage === choice)
    .onClick(() => {
      this.languageMenuOpen = false;
      this.displayLanguage = choice;
    })
  }

  @Builder
  private languageChoices() {
    Column({ space: 2 }) {
      this.languageOption('system')
      this.languageOption('en')
      this.languageOption('zh')
    }.width('100%').padding(6)
  }

  @Builder
  private languageSetting() {
    Row({ space: 12 }) {
      Image($r('app.media.ic_language')).width(20).height(20)
      Text(this.zh ? '应用语言' : 'App language').fontSize(15).fontColor('#1D2941').layoutWeight(1)
      Row({ space: 4 }) {
        Text(languageLabel(this.displayLanguage, this.zh)).fontSize(14).fontColor('#425FD6')
        Image($r('app.media.ic_right')).width(16).height(16)
          .rotate({ angle: this.languageMenuOpen ? -90 : 90 })
      }
    }.id('appLanguage').width('100%').constraintSize({ minHeight: 48 }).padding({ left: 8, right: 8 })
    .accessibilityGroup(true).onClick(() => { this.languageMenuOpen = !this.languageMenuOpen; })
    .bindPopup(this.languageMenuOpen, {
      builder: this.languageChoices,
      placement: Placement.TopRight,
      targetSpace: 4,
      width: 212,
      radius: 18,
      popupColor: Color.White,
      shadow: { radius: 24, offsetY: 4, color: '#2520396B' },
      enableArrow: false,
      autoCancel: true,
      focusable: true,
      onStateChange: (event) => { this.languageMenuOpen = event.isVisible; }
    })
  }

  @Builder
  private menuItem(icon: Resource, text: () => string, hint: () => string, action: () => void) {
    Row({ space: 12 }) {
      Image(icon).width(20).height(20)
      Text(text()).fontSize(15).fontColor('#1D2941').layoutWeight(1)
      Text(hint()).fontSize(14).fontColor('#425FD6')
    }.width('100%').height(48).padding({ left: 8, right: 8 }).onClick(action).accessibilityGroup(true)
  }

  @Builder
  private menu() {
    Column({ space: 8 }) {
      Row({ space: 10 }) {
        this.frog('menuFrog', 32)
        Text(this.zh ? '奶包' : 'naibao').fontSize(19).fontWeight(FontWeight.Bold).fontColor('#1D2941')
        Blank()
        Image($r('app.media.ic_close')).width(40).height(40).padding(10).id('closeMenu')
          .accessibilityText(this.zh ? '关闭' : 'Close menu').onClick(() => { this.drawer = false; })
      }.width('100%')
      Button(this.zh ? '新对话' : 'New chat').fontSize(16).height(46).width('100%').backgroundColor('#385CEC')
        .enabled(!this.isStreaming && !this.composerBusy).onClick(() => { this.switchChat(null); })
      Text(this.zh ? '本次使用的对话' : 'Other chats this session').fontSize(13).fontColor('#687891')
        .margin({ top: 14, bottom: 4 })
      List({ space: 4 }) {
        if (this.sessions.length === 0) {
          ListItem() {
            Text(this.zh ? '新建对话后，可以在这里返回之前的对话。' : 'Start a new chat to keep this one here.')
              .fontSize(14).fontColor('#67768D').lineHeight(21).padding(8)
          }
        }
        ForEach(this.sessions, (session: Session) => {
          ListItem() {
            Row({ space: 10 }) {
              Image($r('app.media.ic_chat')).width(17).height(17).fillColor('#687891')
              Text(session.title()).fontSize(15).fontColor('#25314A').maxLines(1)
                .textOverflow({ overflow: TextOverflow.Ellipsis }).layoutWeight(1)
                .onClick(() => { this.switchChat(session); })
              Image($r('app.media.ic_trash')).width(38).height(38).padding(10).fillColor('#7B879E')
                .accessibilityText(this.zh ? '删除对话' : 'Delete chat')
                .onClick(() => {
                  this.getUIContext().showAlertDialog({
                    message: this.zh ? '删除这段对话？' : 'Delete this chat?',
                    primaryButton: { value: this.zh ? '取消' : 'Cancel', action: () => {} },
                    secondaryButton: { value: this.zh ? '删除' : 'Delete', action: () => {
                      this.sessions = this.sessions.filter((s: Session) => s.id !== session.id);
                    } }
                  });
                })
            }.height(46).width('100%').padding({ left: 6 })
          }
        }, (s: Session) => s.id.toString())
      }.layoutWeight(1).width('100%')
      Divider().color('#E8ECF4')
      this.languageSetting()
      this.menuItem($r('app.media.ic_mic'), () => this.zh ? '语音输入' : 'Dictation',
        () => this.language === 'zh-CN' ? '中文' : 'English',
        () => { if (!this.composerBusy) this.language = this.language === 'zh-CN' ? 'en-US' : 'zh-CN'; })
      this.menuItem($r('app.media.ic_sliders'), () => this.zh ? '显示回复速度' : 'Show reply speed',
        () => this.showSpeed ? (this.zh ? '开' : 'On') : (this.zh ? '关' : 'Off'), () => { this.showSpeed = !this.showSpeed; })
      this.menuItem($r('app.media.ic_right'), () => this.zh ? '高级选项' : 'Advanced',
        () => this.advanced ? '−' : '+', () => { this.advanced = !this.advanced; })
      if (this.advanced) {
        Text('Qwen4 · ' + (this.contextSize / 1024) + 'K · ' + this.liveTokS.toFixed(1) +
          ' tok/s · ' + Math.round(this.liveTtftMs) + ' ms').fontSize(12).fontColor('#52617B')
        this.buildModeBar()
      }
    }.width('84%').constraintSize({ maxWidth: 380 }).height('100%')
    .padding({ left: 16, right: 16, top: 12, bottom: 12 }).alignItems(HorizontalAlign.Start)
    .backgroundColor(Color.White).borderRadius({ topRight: 22, bottomRight: 22 })
    .id('sidebar')
    .transition(TransitionEffect.asymmetric(
      TransitionEffect.translate({ x: '-100%' }).animation({ duration: 260, curve: Curve.EaseOut }),
      TransitionEffect.translate({ x: '-100%' }).animation({ duration: 200, curve: Curve.EaseIn })
    ))
  }

  build() {
    Stack({ alignContent: Alignment.Start }) {
      Column() {
        this.header()
        if (this.messages.length === 0) {
          this.welcome()
        } else {
          this.conversation()
        }
        if (this.statusBanner) {
          Row({ space: 10 }) {
            Text(bannerText(this.statusBanner, this.zh)).fontColor('#526483').fontSize(14).layoutWeight(1)
            if (!this.engineLoaded && !this.engineLoading) {
              Button(this.zh ? '重试' : 'Retry').height(36).fontSize(14).backgroundColor('#385CEC')
                .onClick(() => { this.startChat(); })
            }
          }.width('100%').padding({ left: 18, right: 18, top: 8, bottom: 8 })
        }
        Composer({
          draft: $inputText, attachment: $attachment, busy: $composerBusy, language: $language,
          thinkingMode: $thinkingMode,
          zh: this.zh, streaming: this.isStreaming, loading: !this.engineLoaded, epoch: this.chatEpoch,
          onEditing: (active: boolean) => { this.editing = active; },
          onSend: () => { this.send(); }, onStop: () => { this.engine.stop(); }
        })
      }.height('100%').width('100%').backgroundColor(Color.White)
      .onTouch((event: TouchEvent) => {
        // Wait until release so resizing for the keyboard cannot move the tapped control.
        if (event.type === TouchType.Up && this.editing) {
          this.getUIContext().getFocusController().clearFocus();
        }
      })
      if (this.drawer) {
        Row().width('100%').height('100%').backgroundColor('#500F182F').id('drawerBackdrop')
          .transition(TransitionEffect.opacity(0).animation({ duration: 200, curve: Curve.EaseOut }))
          .onClick(() => { this.drawer = false; })
        this.menu()
      }
    }.width('100%').height('100%').backgroundColor(Color.White)
  }
}
