# Offline speech and scanned page recognition

This C++17 library accepts audio and pixels. The caller handles microphone capture, PDF rendering, language selection and user consent. The [HarmonyOS binding](../../bindings/harmonyos/) runs it on app workers. It can also run independently on a Linux host.

| Input | Processing | Optional Kirin acceleration |
| --- | --- | --- |
| Mono PCM16 at 16 kHz, English or Chinese | SenseVoice Small, up to 30 seconds in windows of up to 10 seconds | First 35 encoder blocks |
| Upright RGBA page, up to 2048 pixels per side | PP-OCRv3 text detection, cropping, line recognition and reading order | Text detection |

The CPU path uses MindSpore Lite MindIR Lite files with the C API on Linux and the HarmonyOS MindSpore Lite NDK on device. The accelerator path uses [MindSpore Lite LLM NNRT](../../src/backend/nnrt/) to execute offline OMC graphs on the Kirin HIAI_F device. The rest of the speech network and the OCR line recognizer stay on the CPU because full FP16 graphs produced incorrect text during device testing. The app retries on CPU if an accelerator graph cannot run. Each call releases its model objects before returning.

Selectable PDF text goes directly through PDF Kit. Check the preview and transcript before sending. Scans with rotated text, handwriting, dense columns and math can give poor results. Speech can miss words near a window boundary. This pipeline does not perform speaker separation.

## Prepare models

Keep inputs, outputs, compiler tools and logs outside the source tree. Check the respective model licenses before use or redistribution. Download the following files with their indicated local names. The converter checks SHA-256 digests before conversion.

| Source | Files in the input directory |
| --- | --- |
| [SenseVoice Small ONNX](https://huggingface.co/csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17/tree/2365baeacb507f821a0c8120fcee3d484dba7a07) | `model.int8.onnx`, `tokens.txt` |
| [PP-OCRv3](https://huggingface.co/SWHL/RapidOCR/tree/main/PP-OCRv3) | Save `ch_PP-OCRv3_det_infer.onnx` as `det.onnx` and `ch_PP-OCRv3_rec_infer.onnx` as `rec.onnx`. |

Use a Linux x86-64 host with Python 3.10, NumPy 2.2.6, ONNX 1.23.2 and the MindSpore Lite 2.6.0 distribution. Set `MSLITE_ROOT` to the unpacked distribution and choose absolute `INPUT` and `OUTPUT` directories. Use a fresh output directory for each build. Conversion expands the INT8 speech checkpoint with its stored scales and zero points and writes FP16 weights. Allow several GiB for temporary files and memory.

```bash
export LD_LIBRARY_PATH="$MSLITE_ROOT/runtime/lib:$MSLITE_ROOT/tools/converter/lib:$MSLITE_ROOT/runtime/third_party/glog:$MSLITE_ROOT/tools/converter/third_party/glog:${LD_LIBRARY_PATH:-}"
converter="$MSLITE_ROOT/tools/converter/converter/converter_lite"
python -B models/recognition/prepare.py "$INPUT" "$OUTPUT" --converter "$converter"
```

For the optional accelerator path, append `--omg "$OMG" --platform kirin9050` to that command. Set `OMG` to an absolute path to the compatible Kirin DDK compiler or a wrapper that sets its own library and Python paths. Use the DDK environment for the compiler only if its libraries conflict with the converter. This path uses stock operators. Revalidate on each target and compiler version.

## Test on Linux

Run these commands from the repository root with the same library paths. The optional last command uses the two original `test_wavs` clips from the SenseVoice repository above. It checks distinctive words and numbers and verifies that a white page returns no text.

```bash
cmake -S models/recognition -B build_recognition -DMSLITE_ROOT="$MSLITE_ROOT" \
  -DLOCAL_LLM_RECOGNITION_TESTS=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build_recognition --parallel
ctest --test-dir build_recognition --output-on-failure
build_recognition/recognition_test "$OUTPUT" "$INPUT/test_wavs/en.wav" "$INPUT/test_wavs/zh.wav"
```

## Stage on a development device

Install the [HarmonyOS app](../../apps/harmonyos_chat/#stage-a-development-build) and set `BUNDLE` and `HDC_TARGET` as described there. Finish any active recording or import first. The following commands replace the matching assets in the app sandbox. Use one matching set of graphs, weights and dictionaries. CPU assets take about 461 MiB. Including accelerator files takes about 689 MiB in total.

```bash
set -eu
dest=data/storage/el2/base/haps/entry/files/recognition-v1
hdc -t "$HDC_TARGET" shell -b "$BUNDLE" "mkdir -p $dest"
files=(frontend.bin speech.txt encoder.ms decoder.ms characters.txt det.ms rec.ms)
if test -f "$OUTPUT/encoder.omc"; then
  files+=(encoder.omc SubGraph_0.weight det.omc)
fi
for name in "${files[@]}"; do
  file="$OUTPUT/$name"
  digest=$(sha256sum "$file" | cut -d' ' -f1)
  hdc -t "$HDC_TARGET" file send -b "$BUNDLE" "$file" "$dest/$name"
  hdc -t "$HDC_TARGET" shell -b "$BUNDLE" "sha256sum $dest/$name" | grep -q "$digest"
done
```

When switching to CPU only, remove the previous optional accelerator files from that directory. The chat engine can lend idle NPU memory for recognition by discarding immutable tensors and rereading them from the original Qwen4 assets. Keep those files available throughout the session.
