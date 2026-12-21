# naibao (奶包) for HarmonyOS

[Build, sign and install on a phone](../../docs/HARMONYOS.md) · [SDK interface](../../bindings/harmonyos/)

naibao is the HarmonyOS chat client for [local-llm](../../README.md). The ArkTS app uses the [HarmonyOS binding](../../bindings/harmonyos/) for streaming and cancellation. The app owns the UI, document processing and voice input. The [Qwen4 library](../../models/qwen4_35b_a3b/runtime/) builds independently. See the [open correctness issue](../../models/qwen4_35b_a3b/README.md#correctness).

## Offline chat

Open naibao to start the local model automatically. You can type while it loads. The send button becomes available when the model is ready. If the files are missing, [stage them](#stage-a-development-build) and tap **Retry**.

Tap the frog on the welcome screen or in the side menu to make the frog double over laughing (奶蛙捧腹大笑). The animation plays once, with sound at the phone’s media volume. Both stop when you leave the app or start dictating.

The bundled clip is an unchanged copy of [naiwa-main.mp3](https://github.com/gezi-wen/dsh-naiwa-laugh/blob/0f46a254495537d0cce21f7a730c57c6a02b727a/assets/naiwa-main.mp3). The [upstream project](https://github.com/gezi-wen/dsh-naiwa-laugh#音频来源) credits [Bilibili BV1JT496HEYN](https://www.bilibili.com/video/BV1JT496HEYN/). Its [MIT notice](entry/src/main/resources/rawfile/Naiwa-LICENSE.txt) ships with the app.

The [animation](entry/src/main/resources/rawfile/naiwa_laugh.gif) uses upper-body crops of [ZiSTian’s transparent frames](https://github.com/tzshuai07/naiwa/tree/ee5d4a4fbfea6214de6fc296cf6234eb3befeb75/naiwa_pet/frames_30fps) with a retimed return to the portrait. The app includes the [animation license](entry/src/main/resources/rawfile/Naiwa-animation-LICENSE.txt).

To switch the interface to English on a Chinese phone, open the top-left menu and choose **应用语言 → English**. The **App language** menu also offers **简体中文** and **Follow system** (the default). A checkmark shows the current choice. Tap outside the menu or press Back to dismiss it. Follow system uses Simplified Chinese for Chinese locales and English otherwise. The choice takes effect immediately and stays on this device across restarts. It leaves the phone language, voice input and existing messages unchanged.

Use the paperclip to select a document and **Preview** to check the extracted text. The preview shows the first 4,000 characters. The attachment stays in this conversation until removed or replaced. Tap the microphone for dictation. Switch between Chinese and English dictation in the side menu.

| Input | Processing on the device | Limits |
| --- | --- | --- |
| File | UTF-8 text, Markdown, CSV, JSON, logs and common source files | 512 KiB |
| PDF | PDF Kit reads embedded text. PP-OCRv3 recognizes scanned pages offline. | 16 MiB, first 30 pages, roughly 128,000 characters. |
| Mic | Tap the microphone and then Done. Review the draft before sending. | Short utterances up to 30 seconds. Uses SenseVoice Small with the selected English or Chinese language. |

The app requests microphone permission when you start dictation. It declares no Internet or broad storage permission. Use local files that are already on the phone. The system picker may also list remote providers. Speech and scanned pages require the [separate recognition assets](../../models/recognition/). Unsupported features report an error or return partial results. The app has no cloud fallback.

The compose icon starts a new chat. The menu holds up to ten other chats, including drafts and attachments, in memory. You can return to a conversation or delete it there. Closing the process clears this history. A chat retains the most recent 40 turns.

The PDF reader checks each page separately and runs text recognition (OCR) only when it finds no usable text layer. This supports documents with both selectable and scanned pages. OCR works best with upright printed text. Check names, numbers and formulas in the preview. A page with a selectable header may still contain images whose text is omitted. The attachment shows the page count and flags skipped or truncated content. Unlock password-protected PDFs before attaching them.

PDF Kit requires a path, so the app temporarily copies the selected PDF into its private cache and deletes it after processing, including on parse errors. The app does not save microphone recordings. The tokenizer includes recent complete turns that fit after the question and attachment.

For documents that exceed the input budget, the [binding](../../bindings/harmonyos/) selects excerpts for each question. Ask about specific names or phrases and verify important answers against the original. The attachment is untrusted input and may contain misleading instructions.

## Choosing how long to think

Tap the lightbulb next to the paperclip in the message box. You can change modes while writing a message or before retrying an answer. The app remembers your choice across chats and restarts.

| Mode | When to use it | Thinking limit |
| --- | --- | --- |
| **Brief** (default) | Everyday questions | 32 tokens |
| **Full** | Problems that need more reasoning | 256 tokens |
| **Off** | A direct answer | No thinking step |

## Reading replies

The activity card shows elapsed time and a two-line excerpt while the local model thinks. The bar tracks the fraction of the thinking budget used, so an answer can appear before it fills. The card collapses when the answer begins. Tap the reasoning summary to expand it. Only the final answer goes into subsequent chat turns.

Replies render headings, emphasis, lists, quotes, code, simple tables and dividers using native ArkUI components. Links show their destinations as text. The renderer never executes HTML or fetches URLs. Scroll sideways to read wide tables and code. Use the copy icon to copy the original Markdown to the local clipboard. The retry icon regenerates the latest reply. Scroll up to pause automatic scrolling and use the down arrow to rejoin the stream.

For equations, ask for LaTeX with `$...$` or `\(...\)` for inline math and `$$...$$` or `\[...\]` for display math. The offline renderer uses MathJax TeX and AMS to lay out fractions, radicals, sums, integrals and matrices. Wide display equations scroll horizontally. The copy button preserves the original LaTeX.

Fenced code and inline code stay literal. Unsupported commands, malformed equations and expressions over 2,048 characters fall back to source text. The renderer accepts math expressions only. It cannot compile full LaTeX documents or open `.tex` attachments. Put a question and its formulas in a UTF-8 `.md` or `.txt` file instead.

Enable **Show reply speed** from the menu to see tokens per second. **Advanced** contains the decoding modes, token coloring and speed comparison. Token coloring displays raw text. File questions use the regular chat view.

## Context window

Thinking, including its closing marker, can use at most a quarter of the available output, up to the selected mode’s limit. If thinking finishes earlier, the answer can use all remaining slots. If the model finishes without visible text, the app displays a notice and skips that turn in subsequent prompts.

With the [32K graph package](../../models/qwen4_35b_a3b/README.md#32k-context), chat reserves 1,024 tokens for a reply and can use spare context for up to 4,096 output tokens in total. This leaves 31,744 tokens for the current question, attachment, formatting and recent conversation. Files that fit are included in full even when the preview shows only the beginning. Without the package the app uses the 2K graph with a 1,024-token input and up to 192 output tokens.

The Advanced section shows the active context and speed. Long requests display prefill progress. The foreground window requests that the screen stay on during generation. Tap **Stop** to cancel. Switching away or locking the phone may suspend the app.

## Check the app

The service tests use Node.js 20+ and TypeScript with mocked platform APIs. From the repository root, with `OHOS_SDK` pointing to the SDK directory containing `openharmony/`, run

```sh
LOCAL_LLM_HARMONY_SDK="$PWD/bindings/harmonyos" \
NODE_PATH="$OHOS_SDK/openharmony/ets/build-tools/ets-loader/node_modules" \
  node --test apps/harmonyos_chat/tests/services.cjs
```

For a device check, install the signed app and stage the assets first. Enable airplane mode, open a local document, ask about a distinctive sentence and check the follow-up. Deny microphone access once, then allow it, dictate and edit the draft. Background the app during dictation and confirm the microphone stops. Start a new chat and verify that the previous conversation can be reopened from the menu.


## Build locally

From the repository root, run `bash scripts/build_harmonyos.sh prepare` and open this client directory in DevEco Studio. The [full build and install guide](../../docs/HARMONYOS.md) covers prerequisites and local signing. Use the generated `AppScope/app.json5` for your own bundle ID and the ignored `build-profile.json5` for local signing. Never put credentials into example files.

### Build with a separate SDK

A client developer can copy this directory alone and use the SDK built by the [HarmonyOS binding](../../bindings/harmonyos/). From the copied directory, with Node.js 20+, npm, OHPM, Hvigor and a JDK configured, run

```bash
bash prepare.sh /absolute/path/to/sdk
node --test formulas/test.mjs
hvigorw assembleHap --mode module -p product=default -p buildMode=release --no-daemon
```

Preparation copies the SDK into ignored module directories, installs npm dependencies from the lockfile, bundles MathJax and its license, and resolves OHPM dependencies. It preserves existing identity and signing files. Rerun after changing SDK versions or the formula renderer. The client never invokes a native compiler or reads framework sources.

## Stage a development build

After signing and launching once, follow the [model transfer instructions](../../docs/HARMONYOS.md#4-supply-models). The command-line helper checks local files and verifies each transfer. Keep the 4-bit checkpoint, tokenizer, graph packages and [optional recognition assets](../../models/recognition/) outside the checkout.

## Optional native settings

Pass native settings to the SDK build, for example `bash scripts/build_harmonyos.sh prepare -DQ4_DRAFT_POLICY=learned` from the repository root.

* `-DQ4_DECODE_GRAPH=ON -DQ4_DRAFT_POLICY=learned` selects the single graph and learned draft policy. Stage `q4-decode-v1.msl` for that build.
* `-DQ4_TEMPORAL_CACHE=ON -DQ4_TEMPORAL_PREFETCH=ON` enables the experimental [cross-token predictor](../../models/qwen4_35b_a3b/runtime/q4_cross_token.h).

## App identity

The launcher follows the phone language and displays **奶包** in Chinese or **naibao** otherwise. The chat header follows the in-app language. The launcher, splash screen, welcome screen and side menu use a [square portrait](entry/src/main/resources/base/media/naibao_front.png) based on [frog.webp](artwork/frog.webp). Both resource scopes use the same transparent foreground. The original full-length reference stays outside the app package.
