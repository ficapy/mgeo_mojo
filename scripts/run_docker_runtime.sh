#!/usr/bin/env bash
set -euo pipefail

TEXT_VALUE="${TEXT:-北京市海淀区中关村大街27号}"

docker run --rm --gpus all -e MGO_TEXT="${TEXT_VALUE}" mgeo-max-capi-repro:runtime
