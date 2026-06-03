#!/usr/bin/env bash
set -euo pipefail

# PaddleOCR inference model -> ONNX
# Supports PaddleOCR 3.x inference.json and older inference.pdmodel layout.

PADDLE_ROOT=${PADDLE_ROOT:-models/paddle}
ONNX_ROOT=${ONNX_ROOT:-models/onnx}
OPSET=${OPSET:-13}
REQUIRE_ALL=${REQUIRE_ALL:-1}

usage() {
  cat <<'USAGE'
Usage: bash scripts/export_paddle_to_onnx.sh [options]

Environment variables:
  PADDLE_ROOT=models/paddle     Paddle inference model root.
  ONNX_ROOT=models/onnx         ONNX output root.
  OPSET=13                      ONNX opset version.
  REQUIRE_ALL=1                 Require cls/det/rec all exist. Set 0 to skip missing models.

Required layout by default:
  models/paddle/cls/{inference.json|inference.pdmodel,inference.pdiparams}
  models/paddle/det/{inference.json|inference.pdmodel,inference.pdiparams}
  models/paddle/rec/{inference.json|inference.pdmodel,inference.pdiparams}

Install dependency if missing:
  python -m pip install paddle2onnx

Options:
  -h, --help                    Show this help.
USAGE
}

if [[ $# -gt 0 ]]; then
  case "$1" in
    -h|--help) usage; exit 0 ;;
    *) echo "[ERROR] Unknown option: $1" >&2; usage; exit 1 ;;
  esac
fi

run_paddle2onnx() {
  if command -v paddle2onnx >/dev/null 2>&1; then
    paddle2onnx "$@"
  elif python -c 'import paddle2onnx' >/dev/null 2>&1; then
    python -m paddle2onnx "$@"
  else
    cat >&2 <<'ERROR'
[ERROR] paddle2onnx not found.

Please install it first:
  python -m pip install paddle2onnx

If you use a virtual environment, activate it before running this script.
ERROR
    exit 127
  fi
}

check_paddle2onnx() {
  if command -v paddle2onnx >/dev/null 2>&1; then
    return 0
  fi
  if python -c 'import paddle2onnx' >/dev/null 2>&1; then
    return 0
  fi
  cat >&2 <<'ERROR'
[ERROR] paddle2onnx not found.

Please install it first:
  python -m pip install paddle2onnx

If you use a virtual environment, activate it before running this script.
ERROR
  exit 127
}

mkdir -p "${ONNX_ROOT}"

convert_one() {
  local name=$1
  local model_dir="${PADDLE_ROOT}/${name}"
  local out_file="${ONNX_ROOT}/${name}.onnx"

  if [[ ! -d "${model_dir}" ]]; then
    if [[ "${REQUIRE_ALL}" == "1" ]]; then
      echo "[ERROR] required ${name} model dir not found: ${model_dir}" >&2
      echo "[HINT] OCR pipeline requires cls/det/rec. Download first:" >&2
      echo "       bash scripts/download_ppocr_models.sh --version v5" >&2
      exit 1
    else
      echo "[WARN] skip ${name}: ${model_dir} not found"
      return 0
    fi
  fi

  local model_filename="inference.json"
  if [[ -f "${model_dir}/inference.json" ]]; then
    model_filename="inference.json"
  elif [[ -f "${model_dir}/inference.pdmodel" ]]; then
    model_filename="inference.pdmodel"
  else
    echo "[ERROR] ${model_dir} has no inference.json or inference.pdmodel"
    exit 1
  fi

  if [[ ! -f "${model_dir}/inference.pdiparams" ]]; then
    echo "[ERROR] ${model_dir} has no inference.pdiparams" >&2
    exit 1
  fi

  echo "[INFO] Convert ${name}: ${model_filename} -> ${out_file}"
  run_paddle2onnx \
    --model_dir "${model_dir}" \
    --model_filename "${model_filename}" \
    --params_filename inference.pdiparams \
    --save_file "${out_file}" \
    --opset_version "${OPSET}" \
    --enable_onnx_checker True
}

check_paddle2onnx
convert_one cls
convert_one det
convert_one rec

echo "[DONE] ONNX models saved to ${ONNX_ROOT}"
