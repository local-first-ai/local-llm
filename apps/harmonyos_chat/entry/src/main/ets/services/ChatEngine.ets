// SPDX-License-Identifier: Apache-2.0
import nativeEngine from 'libqwen4_napi.so';
import { AssetsCheckResult, ChatMessage, ModeOption, WireMessage } from '../model/ChatTypes';

// The native chat worker owns
// tokenization and context budgeting. No URI or audio buffer crosses this API.
export class ChatEngine {
  checkAssets(directory: string): AssetsCheckResult {
    return JSON.parse(nativeEngine.checkAssets(directory)) as AssetsCheckResult;
  }

  load(directory: string, cacheGiB: number, receive: (event: string) => void): boolean {
    return nativeEngine.loadModel(directory, cacheGiB, receive);
  }

  stop(): void {
    nativeEngine.abortGenerate();
  }

  compare(prompt: string, mode: ModeOption, limit: number, thinking: string,
    receive: (event: string) => void): boolean {
    const fastMode = mode.mode === 'dflash2_pld' ? 'dflash2_pld' : 'dflash2';
    const width = mode.mode === 'ar' ? 6 : mode.blockSize;
    return nativeEngine.startCompare(prompt, fastMode, Math.min(limit, 160), width, true, receive, thinking);
  }

  generate(messages: ChatMessage[], mode: ModeOption, limit: number, source: string, thinking: string,
    receive: (event: string) => void): boolean {
    // The final pair holds the user's question and a streaming placeholder.
    // Let the native tokenizer fit recent complete turns, skipping benchmark runs,
    // interrupted requests and their empty or partial replies.
    const history: WireMessage[] = [];
    for (let i = 0; i + 1 < messages.length; i += 2) {
      const question = messages[i];
      const answer = messages[i + 1];
      if (question.role !== 'user' || answer.role !== 'assistant') {
        continue;
      }
      if (i + 2 < messages.length && (!answer.plainText.trim() || answer.interrupted || answer.streaming)) {
        continue;
      }
      history.push({ role: 'user', content: question.plainText });
      if (i + 2 < messages.length) {
        history.push({ role: 'assistant', content: answer.plainText });
      }
    }
    return nativeEngine.startGenerate(JSON.stringify(history), mode.mode, limit, mode.blockSize, true, receive, source, thinking);
  }
}
