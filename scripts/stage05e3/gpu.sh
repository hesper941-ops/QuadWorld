#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONDONTWRITEBYTECODE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
run=outputs/stage05e3
sha256sum -c SHA256SUMS
case "${1:-}" in
  verify) exit 0 ;;
  pilot|formal|check)
    python - <<'PY'
import torch, shutil
from quadworld.net05e3 import check_pack,environment
print(check_pack())
if not torch.cuda.is_available() or torch.cuda.device_count()!=1:
    raise RuntimeError("Expose exactly one GPU with CUDA_VISIBLE_DEVICES")
e=environment(torch.device("cuda:0"))
print(e)
if ("4090" not in e["hardware"] or e["torch"]!="2.8.0+cu128" or e["numpy"]!="2.1.3"
        or e["sklearn"]!="1.6.1" or not e["python"].startswith("3.12.")):
    raise RuntimeError("Check environment against 04C")
if shutil.disk_usage(".").free < 3*1024**3:
    raise RuntimeError("Reserve 3 GiB for results and archive")
PY
    if [[ "$1" != check ]]; then
      python -u -m quadworld.net05e3 "$1"
    fi ;;
  collect)
    test -s "$run/formal/complete.json"
    test -s "$run/pilot/complete.json"
    tar --exclude=latest.pt --exclude=.lock -czf runs05e3.tar.gz "$run/pilot" "$run/formal"
    sha256sum runs05e3.tar.gz > runs05e3.tar.gz.sha256 ;;
  *) echo "Usage: bash scripts/stage05e3/gpu.sh verify|check|pilot|formal|collect" >&2; exit 2 ;;
esac
