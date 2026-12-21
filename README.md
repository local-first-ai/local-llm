# local-llm

English · [简体中文](README.zh-CN.md)

A fully offline chatbot for HarmonyOS powered by **Qwen4-35B-A3B**. It uses Huawei’s Kirin NPU to speed up inference.

| On-device model | What it does | Hugging Face downloads |
| --- | --- | --- |
| Qwen4-35B-A3B (4-bit) | Answers questions and summarizes PDFs, text files, and other documents. | [Qwen4 W4](https://huggingface.co/local-first-ai/Qwen4-35B-A3B-W4) · [DFlash2](https://huggingface.co/local-first-ai/Qwen4-35B-A3B-DFlash2) |
| PP-OCRv3 | Reads text from scanned PDF pages. | [PP-OCRv3](https://huggingface.co/local-first-ai/PP-OCRv3-MSLite) |
| SenseVoice Small | Turns spoken English or Chinese into text. | [SenseVoice](https://huggingface.co/local-first-ai/SenseVoice-MSLite) |

<p align="center">
  <a href="docs/media/chat.mp4"><img src="docs/media/chat.png" width="288" alt="The on-device model answers “what is llm” on a HarmonyOS phone"></a><br>
  <a href="docs/media/chat.mp4">Watch the demo (MP4, 12 seconds)</a>
</p>

Built on [MindSpore Lite](https://github.com/mindspore-ai/mindspore-lite), Huawei’s on-device inference engine.

## Performance

Approximate Qwen4-35B-A3B throughput on a Kirin 9050 Pro phone with 16 GB of RAM.

| Stage | Speed |
| --- | ---: |
| Prefill | 300 tokens/s |
| Decoding | 15 tokens/s |

Speed varies with prompt length and device conditions.

## Quick Start

You’ll need DevEco Studio, the HarmonyOS 6.1.1 toolchain, and a compatible phone with about 39 GiB of free space for the models.

Download the models from the Hugging Face links above. No sign-in is required.

```bash
git clone https://github.com/local-first-ai/local-llm.git
cd local-llm
export OHOS_NDK=/path/to/sdk/default/openharmony/native
bash scripts/build_harmonyos.sh prepare
```

1. Open `apps/harmonyos_chat` in DevEco Studio. Set your bundle name and development signing profile.
2. Connect your phone over USB and run the `entry` module. Close the app after the first launch.
3. [Transfer the models](docs/HARMONYOS.md#4-supply-models), then reopen the app. When **On device** appears, send your first message.

[Installation guide](docs/HARMONYOS.md) · [Inference SDK and tests](docs/BUILD.md) · [License](LICENSE)
