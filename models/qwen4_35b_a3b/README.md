# local-llm on Qwen4-35B-A3B

This runtime combines ARM CPU kernels, HarmonyOS NNRT graphs and a file-backed expert cache. It targets 4-bit Qwen4-35B-A3B on Kirin 9050 Pro. No app, UI framework, Python service or account is required for native inference.

## Correctness

The runtime is experimental. A comparison with single-token decoding found an intermittent difference in output IDs and scores starting at the first generated token. The cause remains unresolved. Check output parity with your own prompts and device configuration.

## Build the runtime

Run from the repository root with `OHOS_NDK` set to the HarmonyOS SDK's native directory. The dedicated build uses CMake and the NDK's C++20 compiler. The [portable tests](../../docs/BUILD.md#run-the-portable-tests) also run on a Linux host.

```sh
cmake -S models/qwen4_35b_a3b -B build_q4 \
  -DCMAKE_TOOLCHAIN_FILE="$OHOS_NDK/build/cmake/ohos.toolchain.cmake" \
  -DOHOS_ARCH=arm64-v8a -DCMAKE_BUILD_TYPE=Release
cmake --build build_q4 --parallel
cmake --build build_q4 --target q4-example
cmake --install build_q4 --prefix "$PWD/build_q4/install"
```

`build_q4/q4-chat` is the inference CLI. Set `-DQ4_BUILD_TOOLS=OFF` to omit the optional BinRunner receiver. The small [q4-example](examples/generate.cc) target is built only on request.

## Use from C++

For an external HarmonyOS CMake project, copy [generate.cc](examples/generate.cc) alongside this `CMakeLists.txt` and pass `-DLocalLLMQwen4_DIR=/path/to/build_q4/install/lib/cmake/LocalLLMQwen4` to the same cross toolchain.

```cmake
cmake_minimum_required(VERSION 3.20)
project(inference LANGUAGES CXX)
find_package(LocalLLMQwen4 CONFIG REQUIRED)
add_executable(inference generate.cc)
target_link_libraries(inference PRIVATE local_llm::qwen4)
```

For an in-tree integration, `add_subdirectory(models/qwen4_35b_a3b/runtime)` defines the same target. This header-only target supplies the include path, CPU instruction flags, C++ language level and system libraries. The [HarmonyOS demo bridge](../../bindings/harmonyos/q4_napi.cc) shows a streaming implementation.

1. Create a [Qwen4Runtime](runtime/q4_runtime.h) on the heap. Call `EnableDecodeGraph()` before `Load()` if you want the single graph. Load the assets once and serialize requests per instance.
2. Call `ResetState()` for an independent prompt. Pass the selected prompt IDs to `Prefill()`. The legacy configuration accepts up to 1,024 input tokens. It returns the first token. A negative result indicates failure or cancellation.
3. Pass the same prompt and first token to `Generate()`. Its result includes that first token. The runtime checks the output limit against the selected context window. Use `GenerateHooks` for token batches, timing and cancellation. The caller owns tokenization and presentation.

## 32K context

The optional 32,768-position configuration requires the external `q4-context-32768-v3.msl` package alongside `q4-prefill-resident-s256.msl` and the original model assets. The package supplies full attention, the 208-slot expert graph and the single decode graph. The original 240-slot graph remains available for legacy clients. Keep all device packages outside the source tree.

```sh
python3 models/qwen4_35b_a3b/tools/verify_graphs.py "$QWEN4_GRAPH_DIR" --verifier 32k
cp "$QWEN4_GRAPH_DIR/q4-context-32768-v3.msl" "$QWEN4_OUT_DIR/"
```

Pass `--context 32768 --ram-gb 5.6` to `q4-chat` or call `SetContext(q4::Context::k32K)` before `Load()` in C++. The CLI defaults to the legacy 2,048-position graph. Use `q4::Context::PromptLimit(capacity, max_tokens)` to reserve output space. A 1,024-token generation allowance leaves 31,744 input tokens, including chat formatting. Input beyond the selected limit is rejected.

Prefill processes up to 1,024 tokens at a time. Target attention keeps all previous positions. Recurrent state, positional offsets and per-layer embeddings continue across blocks. The speculative **draft** uses the last block and subsequent generated tokens. Every proposal is verified using the full target context. Speculative generation supports up to 4,096 output tokens within the selected context window. The model weights retain their original precision.

The ten attention layers keep up to 640 MiB of FP16 keys and values in host memory. They share a 64 MiB DMA buffer and transfer only the live prefix and new rows. This adds copy time as the prompt grows. The smaller expert bank leaves room for staging. The app lowers its default expert RAM budget from 6.3 to 5.6 GiB in this configuration.

## Prepare assets

Use local checkpoints and Kirin 9050 graphs you are authorized to use. The repository contains [reference checksums](weights_manifest.json) and a [verification tool](tools/verify_graphs.py). The compiled graphs and the NPU kernels needed to produce them are separate dependencies. The weight exporters cannot generate these graphs. Without them, the portable tests and demo replay remain available.

Keep both input and output assets outside the checkout. The tested device had 16 GB of RAM. Plan for about 39 GiB of files on the device, plus separate space on the export host for checkpoints and intermediate files.

```sh
export QWEN4_GRAPH_DIR=/path/to/authorized/graphs
export QWEN4_MODEL_DIR=/path/to/Qwen4-35B-A3B
export QWEN4_OUT_DIR=/path/to/local/qwen4_assets
python3 models/qwen4_35b_a3b/tools/verify_graphs.py "$QWEN4_GRAPH_DIR"

exporter=models/qwen4_35b_a3b/export
python3 -m pip install numpy
python3 "$exporter/export_q4_experts.py"
python3 "$exporter/export_q4_resident.py"
python3 "$exporter/export_q4_ple_embed_head.py"

cp "$QWEN4_GRAPH_DIR/q4-prefill-resident-s256.msl" "$QWEN4_GRAPH_DIR/q4-mega-s4-240.msl" \
   "$QWEN4_GRAPH_DIR/q4-ranked-v1.msl" "$QWEN4_OUT_DIR/"
```

The expert exporter expands one expert at a time. It chooses the number of parallel layers from available memory and CPU count, falling back to one worker if memory information is unavailable. Use `python3 "$exporter/export_q4_experts.py" --workers 2` to set the count manually.

The commands above prepare greedy autoregressive inference. To add speculative decoding, export DFlash2 and the draft candidate index. Copy the optional single graph if you plan to use `--decode-graph`.

```sh
python3 -m pip install torch safetensors
export QWEN4_DFLASH_DIR=/path/to/Qwen4-35B-A3B-Dflash2
python3 "$exporter/export_q4_lmhead_xnor1b.py"
python3 "$exporter/export_q4_dflash2.py"
```

For the optional single graph, also run the following commands.

```sh
python3 models/qwen4_35b_a3b/tools/verify_graphs.py "$QWEN4_GRAPH_DIR" --verifier decode
cp "$QWEN4_GRAPH_DIR/q4-decode-v1.msl" "$QWEN4_OUT_DIR/"
```

To train custom predictors and drafts, use the [Q4P2 expert predictors](train/train_q4_predictors_v2.py) and [QAT-v2 draft](train/train_dflash2_qat_v2.py). Both GPU workflows use held-out chats for validation and require the `tokenizers` package. They do not need external prompt files. The standalone draft diagnostics in `train/audit_dflash2_*.py` take a reference `.npz` from [qwen4_ref.py](export/qwen4_ref.py) as a positional argument. The runtime also accepts the exported stock draft. The [acceptance predictor](runtime/q4_acceptance.h) is compiled into the runtime. Reference asset sizes and digests are in the [manifest](weights_manifest.json).

## Run on HarmonyOS

For the signed app, use the [HarmonyOS installer](../../scripts/install_harmonyos.py) as described in the [phone demo](../../apps/harmonyos_chat/README.md).

For the CLI, copy the built executable and assets to an authorized execution environment. If you use BinRunner, build with the default tools enabled and set `HDC_TARGET` and `BR_PORT` for the same device. Run `python3 models/qwen4_35b_a3b/tools/stage_q4_tcp.py` on the host. It installs `q4-recv` via HDC, then transfers the CLI and assets to `@/bin` and `@/q4-assets`. Set `QWEN4_TCP_PORT` if port 18956 is in use. The stager checks SHA-256 before skipping a file, resuming a partial upload or replacing an existing file. Allow enough space for the replacement alongside the old file.

The following commands run **on the device**. The first uses the built-in prompt and prints token IDs and timing events.

```sh
assets=/path/to/q4-assets
./q4-chat --assets "$assets" --dflash 0 --max-tokens 32 --stream
./q4-chat --assets "$assets" --prompt-ids prompt.ids --max-tokens 65 \
  --dflash 1 --block-size 6 --draft-policy learned --decode-graph --stream
```

Use `--prompt-ids` with a file of little-endian 32-bit token IDs or `--prompt-csv` with a comma-separated list. Run `q4-chat --help` for common flags. The default CLI uses DFlash2, the split verifier and the confidence policy. The `--ram-gb 6.3` budget covers the expert cache only. The runtime releases prefill buffers before decoding and retains the expert cache across tokens.

## Inference internals

| Area | Source |
| --- | --- |
| Prefill and request lifecycle | [Runtime](runtime/q4_runtime.h), [per-layer embeddings](runtime/q4_ple_cpu.h) |
| Speculative verification | [Draft](runtime/q4_dflash2_cpu.h), [acceptance](runtime/q4_acceptance.h), [graph stages](runtime/q4_decode_stage.h) |
| Expert movement | [Expert pool](runtime/q4_expert_pool.h), [predictors](runtime/q4_predictors_i8mm.h) |
| CPU and accelerator work | [LM head](runtime/q4_lmhead_i8mm.h), [NNRT buffers](runtime/q4_nnrt.h) |
