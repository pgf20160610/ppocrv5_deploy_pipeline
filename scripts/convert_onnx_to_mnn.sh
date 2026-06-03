#!/usr/bin/env bash
set -euo pipefail

# ONNX -> MNN
# Usage: MNN_CONVERT=/path/to/MNNConvert bash scripts/convert_onnx_to_mnn.sh

MNN_CONVERT=${MNN_CONVERT:-MNNConvert}
ONNX_ROOT=${ONNX_ROOT:-models/onnx}
MNN_ROOT=${MNN_ROOT:-models/mnn}

mkdir -p "${MNN_ROOT}"

convert_one() {
  local name=$1
  local onnx_file="${ONNX_ROOT}/${name}.onnx"
  local mnn_file="${MNN_ROOT}/${name}.mnn"

  if [[ ! -f "${onnx_file}" ]]; then
    echo "[WARN] skip ${name}: ${onnx_file} not found"
    return 0
  fi

  echo "[INFO] Convert ${onnx_file} -> ${mnn_file}"
  "${MNN_CONVERT}" \
    -f ONNX \
    --modelFile "${onnx_file}" \
    --MNNModel "${mnn_file}" \
    --bizCode MNN
}

convert_one det
convert_one cls
convert_one rec

echo "[DONE] MNN models saved to ${MNN_ROOT}"
