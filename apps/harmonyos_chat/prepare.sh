#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Works with just this client directory and an installed local-llm SDK.
set -euo pipefail
if [[ $# != 1 ]]; then echo "Usage: bash prepare.sh /path/to/sdk" >&2; exit 2; fi
sdk=$(cd "$1" && pwd)
cd "$(dirname "$0")"
files=(libs/arm64-v8a/{libqwen4_napi,librecognition_napi,libc++_shared}.so
       types/{libqwen4_napi,librecognition_napi}/{index.d.ts,oh-package.json5} arkts/Recognition.ets)
for file in "${files[@]}"; do
  if [[ ! -s $sdk/$file ]]; then echo "Incomplete SDK, missing $file" >&2; exit 1; fi
done
for file in "${files[@]}"; do
  dest="entry/$file"
  if [[ $file == arkts/* ]]; then dest="entry/src/main/ets/sdk/${file##*/}"; fi
  mkdir -p "$(dirname "$dest")"
  cp "$sdk/$file" "$dest"
done
if [[ ! -e build-profile.json5 ]]; then cp build-profile.example.json5 build-profile.json5; fi
if [[ ! -e AppScope/app.json5 ]]; then cp AppScope/app.example.json5 AppScope/app.json5; fi
npm ci --prefix formulas --ignore-scripts --no-audit --no-fund
node formulas/build.mjs
ohpm install --all
