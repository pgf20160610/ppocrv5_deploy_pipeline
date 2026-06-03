#!/usr/bin/env bash
set -euo pipefail

# Run C++ OCR demo and draw recognized text directly with C++ OpenCV freetype.

CONFIG="configs/ppocr_v5_mobile.yaml"
IMAGE="examples/test.jpg"
JSON_OUTPUT="output/cpp_ocr_result.json"
VIS_OUTPUT="output/cpp_ocr_text_vis.jpg"
FONT_PATH="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
FONT_SIZE="20"
CPP_DEMO="cpp/build/ppocr_demo"

usage() {
  cat <<'USAGE'
Usage: bash scripts/run_cpp_ocr_vis.sh [options]

Options:
  --config <yaml>          Config yaml. Default: configs/ppocr_v5_mobile.yaml
  --image <path>           Input image. Default: examples/test.jpg
  --json-output <path>     C++ OCR JSON output. Default: output/cpp_ocr_result.json
  --vis-output <path>      Text visualization image. Default: output/cpp_ocr_text_vis.jpg
  --font-path <path>       Chinese/CJK font path.
  --font-size <int>        Font size. Default: 20
  --cpp-demo <path>        ppocr_demo executable. Default: cpp/build/ppocr_demo
  -h, --help               Show this help.

Example:
  bash scripts/run_cpp_ocr_vis.sh \
    --image examples/test.jpg \
    --vis-output output/cpp_ocr_text_vis.jpg
USAGE
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --config) CONFIG="$2"; shift 2 ;;
    --image) IMAGE="$2"; shift 2 ;;
    --json-output) JSON_OUTPUT="$2"; shift 2 ;;
    --vis-output) VIS_OUTPUT="$2"; shift 2 ;;
    --font-path) FONT_PATH="$2"; shift 2 ;;
    --font-size) FONT_SIZE="$2"; shift 2 ;;
    --cpp-demo) CPP_DEMO="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "[ERROR] Unknown option: $1" >&2; usage; exit 1 ;;
  esac
done

[[ -x "${CPP_DEMO}" ]] || { echo "[ERROR] cpp demo not executable: ${CPP_DEMO}" >&2; exit 1; }
[[ -f "${CONFIG}" ]] || { echo "[ERROR] config not found: ${CONFIG}" >&2; exit 1; }
[[ -f "${IMAGE}" ]] || { echo "[ERROR] image not found: ${IMAGE}" >&2; exit 1; }

mkdir -p "$(dirname "${JSON_OUTPUT}")" "$(dirname "${VIS_OUTPUT}")"

FONT_ARGS=()
if [[ -f "${FONT_PATH}" ]]; then
  FONT_ARGS=(--font-path "${FONT_PATH}")
else
  echo "[WARN] font not found: ${FONT_PATH}; C++ demo will auto-detect common CJK font paths."
fi

"${CPP_DEMO}" \
  --config "${CONFIG}" \
  --image "${IMAGE}" \
  --json-output "${JSON_OUTPUT}" \
  --vis-output "${VIS_OUTPUT}" \
  "${FONT_ARGS[@]}" \
  --font-size "${FONT_SIZE}" \
  > /dev/null

echo "[DONE] text visualization: ${VIS_OUTPUT}"