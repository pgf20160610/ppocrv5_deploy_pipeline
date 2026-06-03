#!/usr/bin/env bash
set -euo pipefail

# Run ONNX Runtime OCR verification and save visualization/json outputs.

CONFIG="configs/ppocr_v5_mobile.yaml"
IMAGE="examples/test.jpg"
VIS_OUTPUT="output/ocr_vis.jpg"
JSON_OUTPUT="output/ocr_result.json"
FONT_PATH="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
FONT_SIZE="20"

usage() {
  cat <<'USAGE'
Usage: bash scripts/verify_onnx_ocr.sh [options]

Options:
  --config <yaml>          Config yaml. Default: configs/ppocr_v5_mobile.yaml
  --image <path>           Input image. Default: examples/test.jpg
  --vis-output <path>      Visualization output image. Default: output/ocr_vis.jpg
  --json-output <path>     OCR JSON output. Default: output/ocr_result.json
  --font-path <path>       Chinese/CJK font path.
                           Default: /usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc
  --font-size <int>        Visualization font size. Default: 20
  -h, --help               Show this help.

Example:
  bash scripts/verify_onnx_ocr.sh \
    --config configs/ppocr_v5_mobile.yaml \
    --image examples/test.jpg \
    --vis-output output/ocr_vis.jpg \
    --json-output output/ocr_result.json
USAGE
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --config) CONFIG="$2"; shift 2 ;;
    --image) IMAGE="$2"; shift 2 ;;
    --vis-output) VIS_OUTPUT="$2"; shift 2 ;;
    --json-output) JSON_OUTPUT="$2"; shift 2 ;;
    --font-path) FONT_PATH="$2"; shift 2 ;;
    --font-size) FONT_SIZE="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "[ERROR] Unknown option: $1" >&2; usage; exit 1 ;;
  esac
done

if [[ ! -f "${CONFIG}" ]]; then
  echo "[ERROR] config not found: ${CONFIG}" >&2
  exit 1
fi

if [[ ! -f "${IMAGE}" ]]; then
  echo "[ERROR] image not found: ${IMAGE}" >&2
  echo "[HINT] pass --image /path/to/test.jpg" >&2
  exit 1
fi

if [[ ! -f "${FONT_PATH}" ]]; then
  echo "[WARN] font not found: ${FONT_PATH}; verify_onnx.py will auto-detect or fallback."
  FONT_ARGS=()
else
  FONT_ARGS=(--font-path "${FONT_PATH}")
fi

mkdir -p "$(dirname "${VIS_OUTPUT}")" "$(dirname "${JSON_OUTPUT}")"

python tools/verify_onnx.py \
  --config "${CONFIG}" \
  --image "${IMAGE}" \
  --ocr \
  --vis-output "${VIS_OUTPUT}" \
  --json-output "${JSON_OUTPUT}" \
  "${FONT_ARGS[@]}" \
  --font-size "${FONT_SIZE}"

echo "[DONE] visualization: ${VIS_OUTPUT}"
echo "[DONE] json: ${JSON_OUTPUT}"