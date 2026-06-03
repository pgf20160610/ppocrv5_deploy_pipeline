#!/usr/bin/env bash
set -euo pipefail

# Download PP-OCR Paddle inference models into models/paddle/{det,cls,rec}.
#
# Examples:
#   bash scripts/download_ppocr_models.sh --version v5
#   bash scripts/download_ppocr_models.sh --version v4 --lang ch
#   bash scripts/download_ppocr_models.sh --version v3 --skip-cls
#   bash scripts/download_ppocr_models.sh --det-url URL --rec-url URL --cls-url URL

VERSION="v5"
LANG="ch"
MODEL_SIZE="mobile"
OUTPUT_ROOT="models/paddle"
SKIP_CLS=0
FORCE=0

DET_URL=""
REC_URL=""
CLS_URL=""
DICT_OUTPUT="models/dict/ppocr_keys_v1.txt"

usage() {
  cat <<'USAGE'
Usage: bash scripts/download_ppocr_models.sh [options]

Options:
  --version <v5|v4|v3>       PP-OCR model version/series. Default: v5
  --lang <ch|en>             Language family for v3/v4 URLs. Default: ch
  --model-size <mobile>      Model size. Currently defaults to mobile.
  --output-root <dir>        Output directory. Default: models/paddle
  --skip-cls                 Do not download angle classifier model.
  --force                    Re-download and overwrite existing extracted dirs.
  --det-url <url>            Override detector model tar URL.
  --rec-url <url>            Override recognizer model tar URL.
  --cls-url <url>            Override classifier model tar URL.
  --dict-output <path>       Recognition dict output. Default: models/dict/ppocr_keys_v1.txt
  -h, --help                 Show this help.

Downloaded/extracted layout:
  models/paddle/det/{inference.pdmodel|inference.json,inference.pdiparams,...}
  models/paddle/cls/{...}
  models/paddle/rec/{...}

Notes:
  - PP-OCRv5 official package URLs may change with PaddleOCR releases.
    If a v5 URL fails, pass --det-url/--rec-url/--cls-url explicitly.
  - The script accepts both .tar and .tar.gz archives.
USAGE
}

log() { echo "[INFO] $*"; }
warn() { echo "[WARN] $*"; }
err() { echo "[ERROR] $*" >&2; }

while [[ $# -gt 0 ]]; do
  case "$1" in
    --version) VERSION="$2"; shift 2 ;;
    --lang) LANG="$2"; shift 2 ;;
    --model-size) MODEL_SIZE="$2"; shift 2 ;;
    --output-root) OUTPUT_ROOT="$2"; shift 2 ;;
    --skip-cls) SKIP_CLS=1; shift ;;
    --force) FORCE=1; shift ;;
    --det-url) DET_URL="$2"; shift 2 ;;
    --rec-url) REC_URL="$2"; shift 2 ;;
    --cls-url) CLS_URL="$2"; shift 2 ;;
    --dict-output) DICT_OUTPUT="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) err "Unknown option: $1"; usage; exit 1 ;;
  esac
done

if [[ "${MODEL_SIZE}" != "mobile" ]]; then
  warn "Only mobile model-size has built-in URLs now; use --det-url/--rec-url/--cls-url for other sizes."
fi

set_builtin_urls() {
  case "${VERSION}" in
    v5|PP-OCRv5|ppocrv5)
      # PaddleOCR 3.x / PP-OCRv5 official inference package naming.
      DET_URL=${DET_URL:-"https://paddle-model-ecology.bj.bcebos.com/paddlex/official_inference_model/paddle3.0.0/PP-OCRv5_mobile_det_infer.tar"}
      REC_URL=${REC_URL:-"https://paddle-model-ecology.bj.bcebos.com/paddlex/official_inference_model/paddle3.0.0/PP-OCRv5_mobile_rec_infer.tar"}
      CLS_URL=${CLS_URL:-"https://paddleocr.bj.bcebos.com/dygraph_v2.0/ch/ch_ppocr_mobile_v2.0_cls_infer.tar"}
      ;;
    v4|PP-OCRv4|ppocrv4)
      if [[ "${LANG}" == "en" ]]; then
        DET_URL=${DET_URL:-"https://paddleocr.bj.bcebos.com/PP-OCRv4/english/en_PP-OCRv4_det_infer.tar"}
        REC_URL=${REC_URL:-"https://paddleocr.bj.bcebos.com/PP-OCRv4/english/en_PP-OCRv4_rec_infer.tar"}
      else
        DET_URL=${DET_URL:-"https://paddleocr.bj.bcebos.com/PP-OCRv4/chinese/ch_PP-OCRv4_det_infer.tar"}
        REC_URL=${REC_URL:-"https://paddleocr.bj.bcebos.com/PP-OCRv4/chinese/ch_PP-OCRv4_rec_infer.tar"}
      fi
      CLS_URL=${CLS_URL:-"https://paddleocr.bj.bcebos.com/dygraph_v2.0/ch/ch_ppocr_mobile_v2.0_cls_infer.tar"}
      ;;
    v3|PP-OCRv3|ppocrv3)
      if [[ "${LANG}" == "en" ]]; then
        DET_URL=${DET_URL:-"https://paddleocr.bj.bcebos.com/PP-OCRv3/english/en_PP-OCRv3_det_infer.tar"}
        REC_URL=${REC_URL:-"https://paddleocr.bj.bcebos.com/PP-OCRv3/english/en_PP-OCRv3_rec_infer.tar"}
      else
        DET_URL=${DET_URL:-"https://paddleocr.bj.bcebos.com/PP-OCRv3/chinese/ch_PP-OCRv3_det_infer.tar"}
        REC_URL=${REC_URL:-"https://paddleocr.bj.bcebos.com/PP-OCRv3/chinese/ch_PP-OCRv3_rec_infer.tar"}
      fi
      CLS_URL=${CLS_URL:-"https://paddleocr.bj.bcebos.com/dygraph_v2.0/ch/ch_ppocr_mobile_v2.0_cls_infer.tar"}
      ;;
    *)
      err "Unsupported --version '${VERSION}'. Use v5, v4, v3, or provide explicit URLs."
      exit 1
      ;;
  esac
}

download_file() {
  local url=$1
  local dst=$2
  if command -v curl >/dev/null 2>&1; then
    curl -L --fail --retry 3 -o "${dst}" "${url}"
  elif command -v wget >/dev/null 2>&1; then
    wget -O "${dst}" "${url}"
  else
    err "Neither curl nor wget is available."
    exit 1
  fi
}

strip_one_top_dir() {
  local src_dir=$1
  local dst_dir=$2
  local entries
  mapfile -t entries < <(find "${src_dir}" -mindepth 1 -maxdepth 1 -type d -o -mindepth 1 -maxdepth 1 -type f)

  mkdir -p "${dst_dir}"
  if [[ ${#entries[@]} -eq 1 && -d "${entries[0]}" ]]; then
    shopt -s dotglob nullglob
    mv "${entries[0]}"/* "${dst_dir}/"
    shopt -u dotglob nullglob
  else
    shopt -s dotglob nullglob
    mv "${src_dir}"/* "${dst_dir}/"
    shopt -u dotglob nullglob
  fi
}

download_and_extract() {
  local name=$1
  local url=$2
  local out_dir="${OUTPUT_ROOT}/${name}"
  local work_dir="${OUTPUT_ROOT}/.download_tmp_${name}"
  local archive="${work_dir}/${name}.tar"

  if [[ -d "${out_dir}" && "${FORCE}" -ne 1 ]]; then
    warn "skip ${name}: ${out_dir} already exists. Use --force to overwrite."
    return 0
  fi

  rm -rf "${work_dir}"
  mkdir -p "${work_dir}"
  if [[ "${FORCE}" -eq 1 ]]; then
    rm -rf "${out_dir}"
  fi

  log "Download ${name}: ${url}"
  download_file "${url}" "${archive}"

  log "Extract ${name} -> ${out_dir}"
  mkdir -p "${work_dir}/extract"
  tar -xf "${archive}" -C "${work_dir}/extract"
  strip_one_top_dir "${work_dir}/extract" "${out_dir}"
  rm -rf "${work_dir}"

  if [[ ! -f "${out_dir}/inference.pdiparams" ]]; then
    warn "${out_dir} does not contain inference.pdiparams; please verify the archive layout."
  fi
}

dump_dict_from_rec_yml() {
  local rec_yml="${OUTPUT_ROOT}/rec/inference.yml"
  if [[ ! -f "${rec_yml}" ]]; then
    warn "skip dict dump: ${rec_yml} not found"
    return 0
  fi
  mkdir -p "$(dirname "${DICT_OUTPUT}")"
  python - "${rec_yml}" "${DICT_OUTPUT}" <<'PY'
import sys
from pathlib import Path
import yaml

rec_yml = Path(sys.argv[1])
out = Path(sys.argv[2])
data = yaml.safe_load(rec_yml.read_text(encoding="utf-8")) or {}
chars = ((data.get("PostProcess") or {}).get("character_dict") or [])
if not chars:
    raise SystemExit(f"[WARN] no PostProcess.character_dict in {rec_yml}")
out.write_text("\n".join(str(x) for x in chars) + "\n", encoding="utf-8")
print(f"[INFO] Dict saved: {out} ({len(chars)} chars)")
PY
}

set_builtin_urls
mkdir -p "${OUTPUT_ROOT}"

download_and_extract det "${DET_URL}"
if [[ "${SKIP_CLS}" -ne 1 ]]; then
  download_and_extract cls "${CLS_URL}"
else
  warn "skip cls by --skip-cls"
fi
download_and_extract rec "${REC_URL}"
dump_dict_from_rec_yml

log "Done. Paddle inference models saved to ${OUTPUT_ROOT}"
log "Next: bash scripts/export_paddle_to_onnx.sh"