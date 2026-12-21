# local-llm 构建与开发指南

[English](BUILD.md) · 简体中文

local-llm 是面向 HarmonyOS 的端侧大语言模型推理框架。通用引擎通过 C API 加载和运行受支持的 `.msl` 模型。针对麒麟 9050 Pro，项目还提供了 **4 位量化的 Qwen4-35B-A3B** 专用 C++ 推理引擎。两个引擎均可独立构建。

[奶包（naibao）](../apps/harmonyos_chat/) 是基于该框架开发的 HarmonyOS 离线聊天应用，支持流式回复、Markdown 和公式渲染、文档问答、扫描件文字识别及语音输入。

| 我想做什么 | 从哪里开始 |
| --- | --- |
| 在手机上安装奶包 | [构建、签名、安装和传输模型文件](HARMONYOS.md) |
| 开发自己的 HarmonyOS 应用 | [原生 SDK 和 ArkTS 接口](../bindings/harmonyos/) |
| 在 C++ 项目中使用 Qwen4 | [生成文本示例](../models/qwen4_35b_a3b/examples/generate.cc)和[构建指南](../models/qwen4_35b_a3b/README.md) |
| 使用通用推理引擎 | [公共头文件](../include/llm/)、[C API 文档](LLM-API.md)和[示例](../examples/) |
| 了解推理原理 | [引擎设计](DESIGN.md)、[模型封装格式](PROTOCOL.md)和 [Qwen4 运行时](../models/qwen4_35b_a3b/runtime/) |
| 转换模型权重 | [通用导出工具](EXPORTER-GUIDE.md)或 [Qwen4 导出步骤](../models/qwen4_35b_a3b/README.md#prepare-assets) |

**模型文件需要单独准备。** 克隆仓库后即可构建两个推理引擎并运行主机测试。源码和发布包均不包含 NPU 内核代码、已编译的设备计算图、算子安装包或模型权重。要在手机上生成 Qwen4 回复，还需准备[与设备和运行时匹配的计算图、权重及分词器](../models/qwen4_35b_a3b/README.md#prepare-assets)。

## 快速开始

在开发机上配置 HarmonyOS 6.1.1 工具链，将 `OHOS_NDK` 改为本机 SDK 的实际路径。在仓库根目录执行以下命令，按需选择一种构建方式即可。

```bash
export OHOS_NDK=/path/to/sdk/default/openharmony/native
bash scripts/build_harmonyos.sh sdk      # 仅构建原生库和 ArkTS 接口
bash scripts/build_harmonyos.sh prepare  # 构建 SDK 并准备 DevEco Studio 工程
bash scripts/build_harmonyos.sh app      # 完成上述步骤并生成 Release 版 HAP
```

SDK 默认安装到 `build_harmonyos/sdk/`。首次构建应用还需要 Node.js 20 或更高版本、npm、JDK、OHPM 和 Hvigor。默认生成的 HAP 未签名。请在 DevEco Studio 中打开 `apps/harmonyos_chat/`，配置自己的应用包名和开发签名，然后安装到手机。

[安装指南](HARMONYOS.md)介绍了环境配置、签名、通过 USB 传输和校验模型文件的方法及常见问题。暂时没有手机或 HarmonyOS SDK 时，可以先在 Linux 上[运行主机测试](#运行主机测试)。

## 项目结构

local-llm 沿用 MindSpore Lite LLM 的推理和模型转换目录结构。应用通过 SDK 调用推理引擎。引擎本身不依赖应用代码、界面库、麦克风权限或签名配置。

| 目录 | 用途 |
| --- | --- |
| [include/llm/](../include/llm/) 和 [src/](../src/) | 公共 C API 和通用推理引擎 |
| [models/](../models/) | 各模型的专用运行时、工具和测试 |
| [models/recognition/](../models/recognition/) | 使用 MindSpore Lite 转换和运行离线语音识别、扫描件文字识别模型 |
| [export/](../export/) 和 [quant/](../quant/) | 模型转换与量化 |
| [bindings/harmonyos/](../bindings/harmonyos/) | N-API 绑定、ArkTS 类型、流式事件、上下文选取和识别接口 |
| [apps/harmonyos_chat/](../apps/harmonyos_chat/) | 奶包的 ArkUI 界面、Markdown 渲染、PDF 文字提取、端侧 OCR 和语音输入 |

根目录的构建脚本负责推理框架。HarmonyOS 绑定层将两个原生模块、共享的 C++ 运行库、类型声明和后台任务接口打包成 SDK。应用只需该 SDK 和平台开发工具即可单独构建。请将签名文件保存在仓库之外。

奶包通过 HarmonyOS 绑定层调用 Qwen4 专用运行时。当前计算图接收文本输入，文档和语音会先在设备上转成文字。启用 [32K 上下文](../models/qwen4_35b_a3b/README.md#32k-context)后，输入和回复合计最多 32,768 个 token。详见[输入限制和隐私说明](../apps/harmonyos_chat/#offline-chat)。

## 运行主机测试

在 Linux 上准备 CMake 3.20 或更高版本、支持 C++17 的编译器及 Python 3.9 或更高版本。在仓库根目录运行以下命令。

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r models/qwen4_35b_a3b/tests/requirements.txt
cmake -S models/qwen4_35b_a3b -B build_host -DCMAKE_BUILD_TYPE=Release
cmake --build build_host --parallel
ctest --test-dir build_host --output-on-failure
```

这些测试在 CPU 上验证缓存规划、专家权重传输、草稿 token 接受策略和计算图元数据，无需下载模型或准备 SDK、签名账号及真机。

开发 HarmonyOS 应用时，还可以运行[绑定层主机测试](../bindings/harmonyos/#test-on-a-host)和[应用服务测试](../apps/harmonyos_chat/#check-the-app)。

## 构建 Qwen4 推理引擎

设备端运行时使用 HarmonyOS NNRT 和 ARMv8.6 的 FP16、I8MM 及点积指令。将 `OHOS_NDK` 指向 SDK 的 `openharmony/native` 目录后，运行以下命令，构建推理命令行工具并导出可供其他应用使用的 CMake 包。

```sh
cmake -S models/qwen4_35b_a3b -B build_q4 \
  -DCMAKE_TOOLCHAIN_FILE="$OHOS_NDK/build/cmake/ohos.toolchain.cmake" \
  -DOHOS_ARCH=arm64-v8a -DCMAKE_BUILD_TYPE=Release -DQ4_BUILD_TOOLS=OFF
cmake --build build_q4 --parallel
cmake --install build_q4 --prefix "$PWD/build_q4/install"
```

[准备好模型文件](../models/qwen4_35b_a3b/README.md#prepare-assets)后，可在 C++ 应用中链接 `local_llm::qwen4`，或在受支持的设备上运行 `q4-chat`。测试机配有 16 GB 内存，模型文件约占 39 GiB 存储空间。

实验版运行时仍有[输出偶尔不一致的问题](../models/qwen4_35b_a3b/README.md#correctness)。

## 构建通用推理引擎

[src/](../src/) 中的通用引擎使用 C++17 编写，通过 [include/llm/](../include/llm/) 提供 `MSLLM*` 接口。主机构建适合开发和测试，NNRT 后端需要 HarmonyOS 工具链。Qwen4 专用运行时使用独立的 API 和模型文件布局。

```sh
# 需要 Bash、CMake、patch、C/C++ 工具链、Python、pip、setuptools 和 wheel。
# 首次构建会下载 libboundscheck，启用测试后还会下载 GoogleTest。
bash build.sh -t on -j4
ctest --test-dir build --output-on-failure

# 设置 OHOS_NDK 后，交叉编译引擎、示例和 Qwen4 工具。
bash build.sh -b nnrt -j4
```

构建脚本在 `output/` 下生成 `local-llm-<platform>-<version>.tar.gz`，其中包含 `liblocal-llm`、C 头文件、命令行工具和 Python 导出工具的 wheel 包。安装该 wheel 后可使用 `local-llm-export` 和 `local-llm-quantize-gguf`。编译通用模型还需单独安装算子包及兼容的 DDK。

## 参与开发与分发

- [Qwen4 模型目录](../models/qwen4_35b_a3b/)包含推理代码、训练工具和模型专项测试。通用转换工具位于 [export/](../export/) 和 [quant/](../quant/)。
- [奶包 HarmonyOS 应用](../apps/harmonyos_chat/)展示了如何在 ArkTS 中接收 C++ 运行时流式返回的 token。真机安装需要本地开发签名。
- local-llm 源代码按 [Apache-2.0](../LICENSE) 许可协议发布。单独获取的模型权重和设备资源适用各自的许可条款。
- 构建和提交拉取请求前，请阅读[贡献指南](../CONTRIBUTING.md)。如需私下报告安全问题或检查发布内容，请参阅[安全说明](../SECURITY.md)。
