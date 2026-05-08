#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TEXT_VALUE="${TEXT:-深圳市南山区科技园科苑路15号}"

if grep -Eq '^FROM scratch AS runtime$' "${ROOT_DIR}/Dockerfile"; then
  echo "This script requires a temporary Ubuntu-based runtime image." >&2
  echo "Before running it, change 'FROM scratch AS runtime' to an Ubuntu runtime stage so /bin/bash, apt-get, ldd, and strace are available." >&2
  exit 1
fi

docker run --rm --gpus all --entrypoint /bin/bash mgeo-max-capi-repro:runtime -lc "
set -euo pipefail
apt-get update >/dev/null
apt-get install -y --no-install-recommends strace >/dev/null
echo '---LDD-BINARY---'
ldd /app/build/mgeo_max_capi_repro
echo '---LDD-LIBMAX---'
ldd /opt/pixi-env/lib/libmax.so
echo '---STRACE-HITS---'
strace -ff -o /tmp/trace -e trace=file \
  /app/build/mgeo_max_capi_repro \
  --device gpu \
  --text '${TEXT_VALUE}' \
  --model-dir model \
  --mef weights/mgeo.gpu.mef \
  --weights-manifest weights/mgeo.registry.tsv \
  --weights-data weights/mgeo.registry.bin \
  >/tmp/stdout 2>/tmp/stderr
grep -H -E 'libcuda|libnvidia-ml|libcublas|libcublasLt|modular.cfg|mgeo\\.gpu\\.mef|mgeo\\.registry|vocab\\.txt|labels\\.txt' /tmp/trace* | sort -u
echo '---STDOUT---'
cat /tmp/stdout
"
