#!/usr/bin/env bash
# Download the authors' pretrained DTLN ONNX models (MIT license,
# Westhausen & Meyer, INTERSPEECH 2020) into pretrained/dtln/.
# Used only as an external reference system, not as our own model.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p pretrained/dtln
base=https://raw.githubusercontent.com/breizhn/DTLN/master/pretrained_model
for f in model_1.onnx model_2.onnx; do
  curl -fsSL "$base/$f" -o "pretrained/dtln/$f"
done
ls -la pretrained/dtln
