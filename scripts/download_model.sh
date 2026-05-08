#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODEL_DIR="${ROOT_DIR}/model"

mkdir -p "${MODEL_DIR}"

download_if_missing() {
  local url="$1"
  local output_path="$2"
  if [[ -f "${output_path}" ]]; then
    echo "[skip] ${output_path}"
    return
  fi
  wget -O "${output_path}" "${url}"
}

download_if_missing \
  "https://modelscope.cn/models/iic/mgeo_geographic_elements_tagging_chinese_base/resolve/master/pytorch_model.bin" \
  "${MODEL_DIR}/pytorch_model.bin"
download_if_missing \
  "https://modelscope.cn/api/v1/models/iic/mgeo_geographic_elements_tagging_chinese_base/repo?Revision=master&FilePath=config.json" \
  "${MODEL_DIR}/config.json"
download_if_missing \
  "https://modelscope.cn/api/v1/models/iic/mgeo_geographic_elements_tagging_chinese_base/repo?Revision=master&FilePath=configuration.json" \
  "${MODEL_DIR}/configuration.json"
download_if_missing \
  "https://modelscope.cn/api/v1/models/iic/mgeo_geographic_elements_tagging_chinese_base/repo?Revision=master&FilePath=vocab.txt" \
  "${MODEL_DIR}/vocab.txt"
