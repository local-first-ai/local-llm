# Build local-llm and install naibao (奶包) on HarmonyOS

The [naibao chat app](../apps/harmonyos_chat/) is an optional client. Its native dependency is a locally built SDK. The framework and SDK build without DevEco signing credentials, checkpoints or a phone.

| Task | Requirements |
| --- | --- |
| [Run portable tests](BUILD.md#run-the-portable-tests) | Linux, CMake 3.20+, C++17 and Python 3.9+ |
| Build the SDK | Bash, CMake, HarmonyOS 6.1.1 native toolchain for arm64-v8a |
| Build the client | Node.js 20+, npm, DevEco Studio or its JDK, OHPM and Hvigor command-line tools |
| Install the client | A compatible phone or tablet, your own development profile, USB debugging and an authorized HDC connection |
| Generate Qwen4 replies | Compatible Kirin NPU graphs, tokenizer, exported Qwen4 and DFlash2 assets. Tested on Kirin 9050 Pro with 16 GB RAM. Allow roughly 39 GiB for these assets. |

The example targets API 24 and declares API 20 as its minimum. Installing on another chipset does not establish NPU compatibility. The source repository excludes private kernels, the DDK, model weights and signed binaries. A fresh clone can build the app and run tests. It cannot generate Qwen4 replies from source alone. If you have no Qwen4 graphs, you can still test attachment previews and install the optional CPU recognition assets.

## 1. Get the source

Use the Git URL of the repository you have access to or the maintainer's source bundle. For a downloaded release, compare the SHA-256 values with a trusted copy before building. Run the following in the downloaded release directory.

```bash
sha256sum -c SHA256SUMS
git clone ./local-llm.bundle local-llm
cd local-llm
```

You can also unpack `local-llm-source.tar.gz` and enter `local-llm/`. The rest of the guide uses that directory as the working directory. No Git history is needed for the build.

## 2. Build

Use an absolute SDK path. The first client build downloads pinned npm dependencies. On Linux, with the HarmonyOS command-line tools and JDK configured, run

```bash
export OHOS_NDK=/path/to/sdk/default/openharmony/native
bash scripts/build_harmonyos.sh app
```

The command builds the native SDK in `build_harmonyos/sdk/`, prepares the local app files, and runs Hvigor. With the default unsigned profile, the output is `apps/harmonyos_chat/entry/build/default/outputs/default/entry-default-unsigned.hap`. A device requires a signed build.

For IDE development, use `bash scripts/build_harmonyos.sh prepare` to stop before Hvigor. To build just the reusable SDK, use `bash scripts/build_harmonyos.sh sdk`. Native settings go after the mode, for example `bash scripts/build_harmonyos.sh prepare -DQ4_DRAFT_POLICY=learned`. CMake caches options. Use a fresh `LOCAL_LLM_BUILD_DIR` to isolate another configuration.

## 3. Sign and install

Open `apps/harmonyos_chat` in DevEco Studio. Set your own bundle name in the generated `AppScope/app.json5`. For an existing installation, keep the same bundle name and signing identity so the app can reuse its model files. Configure development signing for your device in the local `build-profile.json5`. Keep keystores, certificates and credentials outside the checkout. The preparation script creates the two ignored files once and preserves them on subsequent runs. Keep the example files unsigned and generic.

Connect the phone, enable developer mode and USB debugging, and approve your computer on the device. Run the **entry** module in DevEco Studio to sign, install and launch it. For command-line installation of a signed development HAP, use the same bundle name and select a device explicitly.

```bash
hdc list targets
export HDC_TARGET='your-selected-target'
export BUNDLE='your.registered.bundle'
python3 scripts/install_harmonyos.py --target "$HDC_TARGET" --bundle "$BUNDLE" \
  --hap /path/to/entry-default-signed.hap
```

Pass `--replace` for an update with the same signing identity. Updating restarts the app and clears chats and attachments held in memory. The device verifies the signature. The helper does not read your signing credentials.

## 4. Supply models

### Use the prepared files

The four model repositories below are public on Hugging Face. For chat on Kirin 9050 Pro, download both `.msl` files from [Kirin 32K](https://huggingface.co/local-first-ai/Qwen4-35B-A3B-Kirin/tree/main/kirin9050/context-32k) along with the chat weights.

| Feature | Public downloads | Local directory |
| --- | --- | --- |
| Chat | [Qwen4 W4](https://huggingface.co/local-first-ai/Qwen4-35B-A3B-W4) and [DFlash2](https://huggingface.co/local-first-ai/Qwen4-35B-A3B-DFlash2), including `tiktoken.model` | `q4-assets/` |
| Scanned PDFs and dictation (optional) | [PP-OCRv3](https://huggingface.co/local-first-ai/PP-OCRv3-MSLite) and [SenseVoice](https://huggingface.co/local-first-ai/SenseVoice-MSLite) | `recognition-v1/` |

Download each repository to a separate directory outside the source tree. Run `sha256sum -c SHA256SUMS` inside each directory before combining files. Copy both `.msl` files from `kirin9050/context-32k/` into `q4-assets/` alongside the chat weights.

Use the paths in each repository’s `manifest.json`. Copy the listed files directly into the indicated directory, without subdirectories. Keep manifests, checksums and license files with the original downloads.

Launch the signed development build once, then close it. Set `HDC_TARGET` and `BUNDLE` as shown in [Sign and install](#3-sign-and-install). From the source root, run

```bash
export MODELS=/path/to/downloaded-models
python3 scripts/install_harmonyos.py --target "$HDC_TARGET" --bundle "$BUNDLE" \
  --assets "$MODELS/q4-assets" --recognition "$MODELS/recognition-v1"
```

For chat alone, omit `--recognition "$MODELS/recognition-v1"`. To test OCR and dictation without the chat graphs, omit `--assets "$MODELS/q4-assets"`. The installer verifies each transfer. Reopen the app to use the installed models offline.

### Prepare your own files

Use the [Qwen4 export guide](../models/qwen4_35b_a3b/README.md#prepare-assets), including the DFlash2 and candidate-index steps. Verify your separately supplied graphs with the export guide. The app expects the draft files even when using greedy decoding. Put the matching graph set in `QWEN4_OUT_DIR` and set `QWEN4_MODEL_DIR` to the directory containing `tiktoken.model`.

Launch the development app once to create its sandbox, then close it before changing assets. Check the planned transfer first. The dry run only checks local files and package metadata. It never invokes HDC.

```bash
python3 scripts/install_harmonyos.py --bundle "$BUNDLE" --dry-run \
  --assets "$QWEN4_OUT_DIR" --tokenizer-dir "$QWEN4_MODEL_DIR"
python3 scripts/install_harmonyos.py --target "$HDC_TARGET" --bundle "$BUNDLE" \
  --assets "$QWEN4_OUT_DIR" --tokenizer-dir "$QWEN4_MODEL_DIR"
```

The helper copies only named model files into the app's `q4-assets` directory. It prefers the [32K graph](../models/qwen4_35b_a3b/README.md#32k-context) when present. For the legacy 2K build with `-DQ4_DECODE_GRAPH=ON`, add `--decode-graph`. A matching SHA-256 digest skips a file. A mismatch causes a replacement and a second digest check. Rerun after interruption to retry incomplete files. Other files are left in place. When switching variants, remove any obsolete higher-priority graphs or drafts from the development sandbox before relaunching.

For optional dictation and scanned PDFs, [prepare the recognition models](../models/recognition/#prepare-models). Use a separate directory for the converted files.

```bash
python3 scripts/install_harmonyos.py --target "$HDC_TARGET" --bundle "$BUNDLE" \
  --recognition "$OUTPUT"
```

Reopen the app, wait for **On device**, and send a short prompt. Test voice and OCR using public clips or synthetic documents. Embedded PDF text works without recognition assets. The app requests microphone permission only when you start dictation.

## Troubleshooting

| Symptom | Check |
| --- | --- |
| Missing native types or formula engine | Run the preparation command again after updating the SDK or client. |
| Installation rejected | Check the device authorization, bundle ID, signature, version and supported API level. |
| Sandbox access denied | Use a development build signed for this device and launch it once. |
| Model unavailable | Check that model files are in the selected app sandbox, that the graph matches your chipset and that sufficient memory is available. |
| Dictation or scanned pages unavailable | Stage the matching recognition dictionaries and CPU models, even with NPU acceleration. Check microphone permission. |
