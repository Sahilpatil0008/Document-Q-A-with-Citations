#!/usr/bin/env bash
# Assemble the Hugging Face Space folder.
#   bash space/build.sh /tmp/space && hf upload <user>/document-q-a-with-citations /tmp/space --repo-type space
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="${1:?usage: space/build.sh OUTPUT_DIR}"
rm -rf "$OUT" && mkdir -p "$OUT/eval"
cp "$ROOT/gradio_app.py" "$OUT/app.py"
cp "$ROOT/space/README.md" "$ROOT/space/requirements.txt" "$OUT/"
cp -r "$ROOT/rag" "$OUT/rag"
cp -r "$ROOT/eval/sample_docs" "$OUT/eval/sample_docs"
# Prebuilt llama-cpp-python wheel referenced by requirements.txt (build: space/build_wheel.sh)
if [ -n "${LLAMA_WHEEL:-}" ]; then mkdir -p "$OUT/wheels" && cp "$LLAMA_WHEEL" "$OUT/wheels/"; fi
find "$OUT" -name "__pycache__" -type d -prune -exec rm -rf {} +
echo "Space folder ready: $OUT"; find "$OUT" -type f | sort
