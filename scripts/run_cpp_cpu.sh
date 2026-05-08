#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TEXT_VALUE="${TEXT:-北京市海淀区中关村大街27号}"

cd "${ROOT_DIR}"
python scripts/export_mef.py --device cpu --output weights/mgeo.cpu.mef
MGO_TEXT="${TEXT_VALUE}" ./build/mgeo_max_capi_repro --device cpu --mef weights/mgeo.cpu.mef

