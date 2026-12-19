#!/usr/bin/env bash
# Read immutable Git blobs in a fixed order, independent of local line endings.
set -euo pipefail
src=${1:?Usage: tools/calibration.sh /path/to/llama.cpp}
pin=$(cat "$(dirname "$0")/llama.cpp.rev")
[[ "$(git -C "$src" rev-parse HEAD)" == "$pin" ]] || {
  echo "Expected llama.cpp revision $pin" >&2
  exit 1
}
for file in common/base64.hpp ggml/src/ggml-alloc.c ggml/src/gguf.cpp \
            common/json-schema-to-grammar.cpp src/llama-grammar.cpp \
            src/llama-batch.cpp tools/quantize/quantize.cpp common/log.cpp; do
  printf '// %s\n' "$file"
  git -C "$src" show "$pin:$file"
  printf '\n'
done
