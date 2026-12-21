# local-llm

[English](README.md) · 简体中文

一款基于 **Qwen4-35B-A3B** 的 HarmonyOS 离线聊天应用，使用麒麟 NPU 加速推理。

| 端侧模型 | 功能 | Hugging Face 下载 |
| --- | --- | --- |
| Qwen4-35B-A3B（4 位量化） | 回答问题，阅读和总结 PDF、文本文件等文档。 | [Qwen4 W4](https://huggingface.co/local-first-ai/Qwen4-35B-A3B-W4) · [DFlash2](https://huggingface.co/local-first-ai/Qwen4-35B-A3B-DFlash2) |
| PP-OCRv3 | 识别扫描版 PDF 中的文字。 | [PP-OCRv3](https://huggingface.co/local-first-ai/PP-OCRv3-MSLite) |
| SenseVoice Small | 将中文或英文语音转成文字。 | [SenseVoice](https://huggingface.co/local-first-ai/SenseVoice-MSLite) |

<p align="center">
  <a href="docs/media/chat.mp4"><img src="docs/media/chat.png" width="288" alt="HarmonyOS 手机上本地运行的模型回答“what is llm”"></a><br>
  <a href="docs/media/chat.mp4">观看演示视频（MP4，12 秒）</a>
</p>

本项目基于华为端侧推理引擎 [MindSpore Lite](https://github.com/mindspore-ai/mindspore-lite) 构建。

## 性能

以下是 Qwen4-35B-A3B 在麒麟 9050 Pro 手机（16 GB 内存）上的大致推理速度。

| 阶段 | 速度 |
| --- | ---: |
| 预填充（Prefill） | 300 token/s |
| 解码（Decoding） | 15 token/s |

实际速度受输入长度和设备状态影响。

## 快速开始

请准备 DevEco Studio、HarmonyOS 6.1.1 工具链和兼容的手机，并在手机上为模型预留约 39 GiB 的存储空间。

点击上表中的 Hugging Face 链接即可下载模型，无需登录。

```bash
git clone https://github.com/local-first-ai/local-llm.git
cd local-llm
export OHOS_NDK=/path/to/sdk/default/openharmony/native
bash scripts/build_harmonyos.sh prepare
```

1. 在 DevEco Studio 中打开 `apps/harmonyos_chat`，设置应用包名并配置开发签名。
2. 通过 USB 连接手机，运行 `entry` 模块。首次启动后关闭应用。
3. [传输模型文件](docs/HARMONYOS.md#4-supply-models)，然后重新打开应用。看到“本地运行”后即可开始对话。

[安装指南](docs/HARMONYOS.md) · [推理 SDK 与测试](docs/BUILD.zh-CN.md) · [许可协议](LICENSE)
