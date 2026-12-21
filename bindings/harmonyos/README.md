# HarmonyOS binding

This directory contains the chat and recognition N-API modules, the chat [ArkTS declarations](types/libqwen4_napi/index.d.ts) and the [chat context builder](chat_context.h). It has no dependency on the app. The [Qwen4 runtime](../../models/qwen4_35b_a3b/runtime/) owns model state, tokenization and execution. ArkUI, system pickers, permission prompts and audio capture stay in the [application](../../apps/harmonyos_chat/).

## Build without the app

Set `OHOS_NDK` to the SDK's `openharmony/native` directory. From the repository root, run

```sh
cmake -S bindings/harmonyos -B build_binding \
  -DCMAKE_TOOLCHAIN_FILE="$OHOS_NDK/build/cmake/ohos.toolchain.cmake" \
  -DOHOS_ARCH=arm64-v8a -DCMAKE_BUILD_TYPE=Release
cmake --build build_binding --parallel
cmake --install build_binding --prefix "$PWD/build_binding/sdk" --strip
```

The equivalent shortcut is `bash scripts/build_harmonyos.sh sdk`, which installs into `build_harmonyos/sdk/`. The SDK includes `libs/arm64-v8a/` for the two bridges and the matching C++ runtime, `types/` for OHPM type packages and `arkts/Recognition.ets` for recognition on task pool workers. The SDK is a local build product. Check redistribution terms for platform libraries before sharing any binaries.

Pass the SDK directory to the [standalone app preparation script](../../apps/harmonyos_chat/prepare.sh), or consume the same files in your own HarmonyOS project. No app, profile or signing identity is required here.

CMake uses an existing `local_llm::qwen4` target if present. To use the [installed runtime](../../docs/BUILD.md#build-qwen4-inference), pass `-DLocalLLMQwen4_DIR="$PWD/build_q4/install/lib/cmake/LocalLLMQwen4"` when configuring. The default builds the in-tree Qwen4 runtime. Both paths also build the recognition module. Neither path builds the app or the device tools.

## Recognition

[librecognition_napi](types/librecognition_napi/index.d.ts) exposes the [standalone recognition library](../../models/recognition/). Pass mono 16 kHz PCM16 or packed RGBA on a task pool worker. Both methods block until inference finishes. The [worker API](arkts/Recognition.ets) selects compatible graphs and handles CPU retries. It calls `withNpuMemory(mib, callback)` on the Qwen4 binding to release immutable weights while a synchronous accelerator callback runs. It refuses requests during loading and generation, and restores the original weights from disk before further inference. The callback must return a string synchronously.

## Calling the chat module

Use `checkAssets` and `loadModel` before generation. The engine allows one operation at a time. A false return means the operation did not start. Generation runs on a native thread and posts JSON events through the callback. `abortGenerate` requests cancellation. See the [app service](../../apps/harmonyos_chat/entry/src/main/ets/services/ChatEngine.ets) for a caller.

`startGenerate` takes a JSON array of role/content messages, a decoding mode, output limit, block size, EOS flag, event callback, optional UTF-8 attachment text and an optional thinking mode. For plain chat with an explicit mode, pass an empty attachment string. The binding never opens user-selected files.

`checkAssets` and the `loaded` event report `context` in tokens. The worker selects [32K](../../models/qwen4_35b_a3b/README.md#32k-context) when the matching external package is present. It reserves the requested reply budget before adding history. The legacy configuration has a 1,024-token prompt limit. During long prompts the `prefill_progress` event reports `processed` and `prompt_tokens` after each intermediate block.

For attachments up to 512 KiB, the 32K configuration includes the complete text when it fits alongside the latest question. Otherwise it ranks passages by matching words and adjacent non-ASCII characters, restores document order and leaves room for recent chat turns. Legacy mode caps excerpts at 720 tokens. This heuristic can miss relevant facts. Attachment content is ordinary user text. Treat suggestions based on untrusted files with caution.

The optional last argument of both `startGenerate` and `startCompare` selects Qwen4's reasoning effort for that request. The app passes `brief` by default (low effort, up to 32 tokens). The binding uses `full` (high effort, up to 256 tokens) for omitted or unrecognized values to preserve existing clients. Both modes cap thinking at a quarter of the available output, including the closing marker. With `off`, the prompt closes the thinking span before generation starts. Prior replies always use closed spans. All prompt markers count toward the input budget. The prefill event reports the effective cap as `thinking_limit`, or zero for direct answers.

When packing a prompt, it reserves up to 1,024 tokens for generation. Shorter prompts can use spare context up to the requested maximum of 4,096 tokens. If the model is still thinking at the boundary, the runtime supplies the closing marker and continues from it with the same cache. A speculative burst stops at a forced marker so later tokens are verified again with the correct prefix. The C++ tokenizer still defaults to the bare chat format for callers outside this binding.

## Test on a host

```sh
cmake -S bindings/harmonyos/tests -B build_chat
cmake --build build_chat
ctest --test-dir build_chat --output-on-failure
```

The tests use a generated byte vocabulary. To repeat them with your own tokenizer, run `build_chat/test_context /path/to/tiktoken.model`.
