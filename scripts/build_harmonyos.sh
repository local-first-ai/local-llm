#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Build the native SDK separately. Preparing a client never signs or installs it.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
build="${LOCAL_LLM_BUILD_DIR:-$root/build_harmonyos}"
mode=${1:-app}
case "$mode" in
  sdk|prepare|app) ;;
  *) echo "Usage: bash scripts/build_harmonyos.sh [sdk|prepare|app] [CMake options...]" >&2; exit 2 ;;
esac
if (( $# )); then shift; fi
: "${OHOS_NDK:?Set OHOS_NDK to the SDK openharmony/native directory}"
cmake -S "$root/bindings/harmonyos" -B "$build/native" \
  -DCMAKE_TOOLCHAIN_FILE="$OHOS_NDK/build/cmake/ohos.toolchain.cmake" \
  -DOHOS_ARCH=arm64-v8a -DOHOS_STL=c++_shared -DCMAKE_BUILD_TYPE=Release "$@"
cmake --build "$build/native" --parallel "${JOBS:-4}"
cmake --install "$build/native" --prefix "$build/sdk" --strip
if [[ $mode == sdk ]]; then exit 0; fi
bash "$root/apps/harmonyos_chat/prepare.sh" "$build/sdk"
if [[ $mode == app ]]; then
  cd "$root/apps/harmonyos_chat"
  hvigorw assembleHap --mode module -p product=default -p buildMode=release --no-daemon
fi
