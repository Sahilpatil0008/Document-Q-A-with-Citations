#!/usr/bin/env bash
# Build a portable llama-cpp-python wheel (AVX2, no native-CPU tuning) for the Space's Python 3.12.
#   bash space/build_wheel.sh /tmp/wheels
set -euo pipefail
OUT="${1:?usage: space/build_wheel.sh OUTPUT_DIR}"
docker build -t llama-wheel "$(dirname "$0")/wheel"
mkdir -p "$OUT" && docker run --rm -v "$OUT":/out llama-wheel sh -c 'cp /wheels/*.whl /out/'
