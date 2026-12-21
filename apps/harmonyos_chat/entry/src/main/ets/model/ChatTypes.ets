// SPDX-License-Identifier: Apache-2.0

export interface WireMessage {
  role: string;
  content: string;
}

export class BurstChunk {
  id: number;
  text: string;
  accepted: number;
  isPld: boolean;

  constructor(id: number, text: string, accepted: number, isPld: boolean) {
    this.id = id;
    this.text = text;
    this.accepted = accepted;
    this.isPld = isPld;
  }
}

export class CompareResult {
  prompt: string = '';
  fastModeLabel: string = 'DFlash2 B=6';
  fastText: string = '';
  arText: string = '';
  fastTokS: number = 0;
  arTokS: number = 0;
  fastAvgAl: number = 1.0;
  fastTokens: number = 0;
  arTokens: number = 0;
  fastDecodeMs: number = 0;
  arDecodeMs: number = 0;
  fastL1Pct: number = 0;
  arL1Pct: number = 0;
  fastUfs: number = 0;
  arUfs: number = 0;
  speedup: number = 0;
  exactMatch: boolean = false;
  activeSide: string = 'fast';
  finished: boolean = false;
}

@Observed
export class ChatMessage {
  startedAt: number = Date.now();
  thinkingMs: number = 0;
  thinkingUsed: number = 0;
  thinkingLimit: number = 0;
  readingPercent: number = 0;
  sourceId: number = 0;
  sourceName: string = '';
  interrupted: boolean = false;
  id: number;
  role: string; // 'user' | 'assistant' | 'compare'
  plainText: string;
  thinkText: string;
  chunks: BurstChunk[];
  modeLabel: string;
  tokS: number;
  avgAl: number;
  prefillMs: number;
  decodeMs: number;
  genTokens: number;
  l1Pct: number;
  ufs: number;
  streaming: boolean;
  showThink: boolean;
  compare: CompareResult | null;

  constructor(id: number, role: string, plainText: string, modeLabel: string = '') {
    this.id = id;
    this.role = role;
    this.plainText = plainText;
    this.thinkText = '';
    this.chunks = [];
    this.modeLabel = modeLabel;
    this.tokS = 0;
    this.avgAl = 1.0;
    this.prefillMs = 0;
    this.decodeMs = 0;
    this.genTokens = 0;
    this.l1Pct = 0;
    this.ufs = 0;
    this.streaming = false;
    this.showThink = false;
    this.compare = null;
  }

  clone(): ChatMessage {
    const m = new ChatMessage(this.id, this.role, this.plainText, this.modeLabel);
    m.sourceId = this.sourceId;
    m.sourceName = this.sourceName;
    m.interrupted = this.interrupted;
    m.thinkText = this.thinkText;
    if (this.chunks.length) { m.chunks = this.chunks.slice(); }
    m.tokS = this.tokS;
    m.avgAl = this.avgAl;
    m.prefillMs = this.prefillMs;
    m.decodeMs = this.decodeMs;
    m.genTokens = this.genTokens;
    m.l1Pct = this.l1Pct;
    m.ufs = this.ufs;
    m.streaming = this.streaming;
    m.showThink = this.showThink;
    if (this.compare !== null) {
      const c = new CompareResult();
      c.prompt = this.compare.prompt;
      c.fastModeLabel = this.compare.fastModeLabel;
      c.fastText = this.compare.fastText;
      c.arText = this.compare.arText;
      c.fastTokS = this.compare.fastTokS;
      c.arTokS = this.compare.arTokS;
      c.fastAvgAl = this.compare.fastAvgAl;
      c.fastTokens = this.compare.fastTokens;
      c.arTokens = this.compare.arTokens;
      c.fastDecodeMs = this.compare.fastDecodeMs;
      c.arDecodeMs = this.compare.arDecodeMs;
      c.fastL1Pct = this.compare.fastL1Pct;
      c.arL1Pct = this.compare.arL1Pct;
      c.fastUfs = this.compare.fastUfs;
      c.arUfs = this.compare.arUfs;
      c.speedup = this.compare.speedup;
      c.exactMatch = this.compare.exactMatch;
      c.activeSide = this.compare.activeSide;
      c.finished = this.compare.finished;
      m.compare = c;
    }
    return m;
  }
}

export interface AssetsCheckResult {
  context?: number;
  ready: boolean;
  dir: string;
  found: number;
  total: number;
  missing: string[];
}

export interface EngineStatusResult {
  loaded: boolean;
  busy: boolean;
  tokenizerLoaded: boolean;
  loadMs: number;
  dmaMiB: number;
  ramGb: number;
  assetsDir: string;
}

export interface NapiEvent {
  event: string;
  side?: string;
  mode?: string;
  stage?: string;
  progress?: number;
  message?: string;
  load_ms?: number;
  dma_mib?: number;
  ram_gb?: number;
  prompt_tokens?: number;
  processed?: number;
  context?: number;
  prefill_ms?: number;
  decode_ms?: number;
  step?: number;
  B?: number;
  accepted?: number;
  pld?: number;
  step_ms?: number;
  inst_tok_s?: number;
  cum_tok_s?: number;
  tok_s?: number;
  avg_al?: number;
  gen_tokens?: number;
  l1_pct?: number;
  ufs?: number;
  text?: string;
  think?: string;
  thinking_limit?: number;
  fast_tok_s?: number;
  ar_tok_s?: number;
  speedup?: number;
  fast_al?: number;
  fast_l1_pct?: number;
  ar_l1_pct?: number;
  fast_ufs?: number;
  ar_ufs?: number;
  exact_match?: boolean;
  aborted?: boolean;
}

export interface ModeOption {
  id: string;
  label: string;
  mode: string;
  blockSize: number;
}

export const MODE_OPTIONS: ModeOption[] = [
  { id: 'df6', label: 'DFlash2 B=6', mode: 'dflash2', blockSize: 6 },
  { id: 'df4', label: 'DFlash2 B=4', mode: 'dflash2', blockSize: 4 },
  { id: 'dfp', label: 'DFlash2+PLD', mode: 'dflash2_pld', blockSize: 6 },
  { id: 'ar1', label: 'AR-B1', mode: 'ar', blockSize: 1 }
];
