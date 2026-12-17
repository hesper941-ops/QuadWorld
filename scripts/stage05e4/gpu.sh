#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONDONTWRITEBYTECODE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
run=outputs/stage05e4_ready
sha256sum -c SHA256SUMS
case "${1:-}" in
  verify|check|pilot|formal)
    python -u -m quadworld.train05e4 "$1" ;;
  collect)
    python - <<'PY'
from quadworld.train05e4 import BASE,finished,read_json
spec=read_json(BASE/"formal/protocol.json")["spec"]
for phase in ("pilot","formal"):
    finished(phase,spec)
PY
    find "$run/pilot" "$run/formal" -type f -not -name '*.partial' -print0 | sort -z | xargs -0 sha256sum > RESULTS.sha256
    tar --exclude='*.partial' -czf runs05e4.tar.gz RESULTS.sha256 "$run/pilot" "$run/formal"
    sha256sum runs05e4.tar.gz > runs05e4.tar.gz.sha256 ;;
  *) echo "Usage: bash scripts/stage05e4/gpu.sh verify|check|pilot|formal|collect" >&2; exit 2 ;;
esac
