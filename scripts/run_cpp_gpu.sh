#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TEXT_VALUE="${TEXT:-北京市海淀区中关村大街27号}"

cd "${ROOT_DIR}"
MGO_TEXT="${TEXT_VALUE}" ./build/mgeo_max_capi_repro

