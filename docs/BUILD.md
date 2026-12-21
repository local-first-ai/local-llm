# Building and developing local-llm

English · [简体中文](BUILD.zh-CN.md)

Run language models locally on HarmonyOS. local-llm provides a C API for inference with supported `.msl` models and a specialized C++ runtime for **Qwen4-35B-A3B in 4-bit precision** on Kirin 9050 Pro. Both build independently of the [naibao (奶包) HarmonyOS chat app](../apps/harmonyos_chat/).

| Goal | Start here |
| --- | --- |
| Install the offline chat app | [Build, sign, install and stage models](HARMONYOS.md) |
| Build a different HarmonyOS client | [Reusable native SDK and ArkTS types](../bindings/harmonyos/) |
| Integrate Qwen4 in a native client | [C++ example](../models/qwen4_35b_a3b/examples/generate.cc) and [build guide](../models/qwen4_35b_a3b/README.md) |
| Use the general engine | [Public headers](../include/llm/), [C API](LLM-API.md) and [examples](../examples/) |
| Understand inference | [Engine design](DESIGN.md), [package format](PROTOCOL.md) and [Qwen4 runtime](../models/qwen4_35b_a3b/runtime/) |
| Export weights | [General exporter](EXPORTER-GUIDE.md) or [Qwen4 export steps](../models/qwen4_35b_a3b/README.md#prepare-assets) |

**Device assets are separate.** The source and release archives exclude NPU kernel code, compiled device graphs, operator installers and model weights. You can build both runtimes and run the portable tests from this repository. Live Qwen4 inference requires [compatible graphs and checkpoints](../models/qwen4_35b_a3b/README.md#prepare-assets) supplied separately.

## Quick start

After cloning or unpacking the source, run these commands from the repository root with the HarmonyOS 6.1.1 toolchain configured. Choose the build you need.

```bash
export OHOS_NDK=/path/to/sdk/default/openharmony/native
bash scripts/build_harmonyos.sh sdk      # Native libraries and ArkTS API only
bash scripts/build_harmonyos.sh prepare  # Also prepare the client for DevEco Studio
bash scripts/build_harmonyos.sh app      # Also build a release HAP
```

See the [installation guide](HARMONYOS.md) for prerequisites, signing with your own identity, verified USB transfers and troubleshooting. For Linux development without a phone or SDK, start with the [portable tests](#run-the-portable-tests).

## Architecture

local-llm follows the MindSpore Lite LLM layout for inference and conversion. The HarmonyOS client is an optional consumer. The native engines do not depend on app code, UI libraries, microphone permissions or signing profiles.

| Directory | Responsibility |
| --- | --- |
| [include/llm/](../include/llm/) and [src/](../src/) | Public C API and general engine |
| [models/](../models/) | Model-specific runtimes, tools and tests |
| [models/recognition/](../models/recognition/) | MindSpore Lite conversion and inference for offline dictation and scanned pages |
| [export/](../export/) and [quant/](../quant/) | Model conversion and quantization |
| [bindings/harmonyos/](../bindings/harmonyos/) | N-API, ArkTS types, streaming events, text context selection and recognition |
| [apps/harmonyos_chat/](../apps/harmonyos_chat/) | ArkUI chat, native Markdown rendering, PDF text extraction, on-device OCR and offline dictation |

The root build owns the inference framework. It never builds the client. The HarmonyOS binding installs two native modules, the shared C++ runtime, typed interfaces and a worker API into a local SDK. The app can build separately with just that SDK and the platform tools. No model sources or signing files cross the boundary.

The chat app uses the specialized Qwen4 runtime via the HarmonyOS binding. Its current graph accepts text. The optional [32K configuration](../models/qwen4_35b_a3b/README.md#32k-context) extends the input and reply budget to 32,768 tokens combined. See the [input limits and privacy behavior](../apps/harmonyos_chat/#offline-chat).

## Run the portable tests

On Linux with CMake 3.20+, a C++17 compiler and Python 3.9+, run these commands from the repository root. The tests exercise cache planning, expert transfers, draft acceptance and graph metadata using the CPU. They require no SDK, model download, signing account or device.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r models/qwen4_35b_a3b/tests/requirements.txt
cmake -S models/qwen4_35b_a3b -B build_host -DCMAKE_BUILD_TYPE=Release
cmake --build build_host --parallel
ctest --test-dir build_host --output-on-failure
```

For the optional HarmonyOS client, see the [portable binding tests](../bindings/harmonyos/#test-on-a-host) and [app service tests](../apps/harmonyos_chat/#check-the-app).

## Build Qwen4 inference

The device runtime uses ARMv8.6 FP16, I8MM and dot product instructions with HarmonyOS NNRT. Set `OHOS_NDK` to the SDK's `openharmony/native` directory. The command below builds the inference CLI and exports a CMake package for other applications.

```sh
cmake -S models/qwen4_35b_a3b -B build_q4 \
  -DCMAKE_TOOLCHAIN_FILE="$OHOS_NDK/build/cmake/ohos.toolchain.cmake" \
  -DOHOS_ARCH=arm64-v8a -DCMAKE_BUILD_TYPE=Release -DQ4_BUILD_TOOLS=OFF
cmake --build build_q4 --parallel
cmake --install build_q4 --prefix "$PWD/build_q4/install"
```

Link `local_llm::qwen4` in a C++ client or run `q4-chat` on a supported device. [Prepare the assets](../models/qwen4_35b_a3b/README.md#prepare-assets) first. The model weights are separate. A 16 GB phone and roughly 39 GiB of asset storage were used in testing.

The experimental runtime has an [unresolved output mismatch](../models/qwen4_35b_a3b/README.md#correctness).

## Build the general engine

The C++17 engine in [src/](../src/) exposes `MSLLM*` through [include/llm/](../include/llm/). Its host build supports development and tests. The NNRT backend requires the HarmonyOS toolchain. The specialized Qwen4 runtime has its own API and asset layout.

```sh
# Requires Bash, CMake, patch, a C/C++ toolchain, Python, pip, setuptools and wheel.
# The first build fetches libboundscheck and, for tests, GoogleTest.
bash build.sh -t on -j4
ctest --test-dir build --output-on-failure

# With OHOS_NDK set, cross-compile the engine, examples and Qwen4 tools.
bash build.sh -b nnrt -j4
```

The build writes a `local-llm-<platform>-<version>.tar.gz` archive to `output/`. It contains `liblocal-llm`, the C headers, command-line tools and the Python export wheel. The wheel provides `local-llm-export` and `local-llm-quantize-gguf`. General model compilation requires a separately installed operator package and compatible DDK.

## Project and distribution

* [Models](../models/qwen4_35b_a3b/) contains inference, training utilities and model-specific tests. [Export](../export/) and [quant](../quant/) contain the general conversion tools.
* The [naibao (奶包) HarmonyOS chat app](../apps/harmonyos_chat/) shows how to stream tokens from the C++ runtime into an ArkTS app. Installing it on a phone requires a local signing profile.
* local-llm source is licensed under [Apache-2.0](../LICENSE). Check the terms for separately obtained checkpoints and device assets.
* See [Contributing](../CONTRIBUTING.md) for builds and pull requests and [Security](../SECURITY.md) for private reporting and release checks.
