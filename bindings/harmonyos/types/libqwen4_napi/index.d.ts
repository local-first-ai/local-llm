export const loadModel: (
  assetsDir: string,
  ramGb: number,
  onEvent: (json: string) => void
) => boolean;

export const startGenerate: (
  messagesJson: string,
  mode: string,
  maxTokens: number,
  blockSize: number,
  stopEos: boolean,
  onEvent: (json: string) => void,
  attachment?: string,
  thinking?: string
) => boolean;

export const startCompare: (
  prompt: string,
  fastMode: string,
  maxTokens: number,
  blockSize: number,
  stopEos: boolean,
  onEvent: (json: string) => void,
  thinking?: string
) => boolean;

export const abortGenerate: () => void;

export const checkAssets: (assetsDir: string) => string;

export const getStatus: () => string;

export const withNpuMemory: (mib: number, run: () => string) => string;
