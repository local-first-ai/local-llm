# Contributing to local-llm

## Where changes belong

* General inference and public C API changes belong in [src/](src/) and [include/llm/](include/llm/). Keep [API documentation](docs/LLM-API.md) and [package format](docs/PROTOCOL.md) in sync with behavior.
* Qwen4 execution, scheduling and memory management live in [the model runtime](models/qwen4_35b_a3b/runtime/). Keep both native engines independent of application headers and platform UI libraries.
* Put N-API and its ArkTS declarations in [bindings/harmonyos/](bindings/harmonyos/). Keep speech and OCR inference in [models/recognition/](models/recognition/), device scheduling in the binding and pickers, capture, PDF rendering and permissions in the [HarmonyOS client](apps/harmonyos_chat/). The client consumes an installed SDK. Avoid relative paths to framework sources in the client. Run the binding and app tests described in their READMEs when changing that boundary.
* Add portable tests under [model tests](models/qwen4_35b_a3b/tests/) and register C++ tests in their CMake file. Keep performance reports, device traces and test datasets outside the repository.

## Before opening a pull request

1. Build from the repository root using the [portable test instructions](docs/BUILD.md#run-the-portable-tests). For general engine changes run `bash build.sh -t on -j4` and `ctest --test-dir build --output-on-failure`. The build script recreates `build/` by default. Keep personal files elsewhere.
2. For device changes, cross-compile the affected target. Describe what you tested on hardware and what you only compiled. Keep the tests reproducible without a signing account wherever possible.
3. Stage the specific files you intend to contribute. Review `git diff --cached --stat` and `git diff --cached`, then run the checks below. See [Security](SECURITY.md) before sharing data or logs.

```sh
git diff --cached --check
python3 -B scripts/check_public_files.py
python3 -B scripts/test_distribution.py
```

Keep private device assets outside the checkout. The optional graph test reads a separately supplied graph from `QWEN4_GRAPH_DIR`. The portable suite works without it.

Describe the problem, the change and how a reviewer can verify it. Use the existing Apache-2.0 license header or SPDX identifier for new source files.

## Performance and correctness

Use the same model assets, prompts, output limits and cache settings for both builds. Report the chipset, graph mode, draft policy, number of passes and variability. Separate cold load, prefill, decode and end-to-end UI time. Compute pooled decode throughput as total timed tokens divided by total timed seconds. Report process RSS and accelerator memory separately when overlap is unknown.

Compare generated IDs with a greedy reference and document any score differences. A timing improvement alone cannot establish output equivalence.
