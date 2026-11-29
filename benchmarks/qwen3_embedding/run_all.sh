#!/usr/bin/env bash
# Full sweep on one Trainium instance: offline -> online -> profiles -> report.
#
#   TAG=main TP=8 LNC=2 ./run_all.sh
#
# All three phases share one compile cache (same TAG, same buckets), so only the
# first one pays for compilation.
set -euo pipefail
cd "$(dirname "$0")"

export TAG=${TAG:-main} TP=${TP:-8} LNC=${LNC:-2} MAX_TOKENS=${MAX_TOKENS:-2048}
export NEURON_LOGICAL_NC_CONFIG=$LNC
export VLLM_CACHE_ROOT=${VLLM_CACHE_ROOT:-$HOME/.cache/vllm-exp/$TAG}
export TORCH_DEVICE_BACKEND_AUTOLOAD=0   # DLAMI ships torch-neuronx; see setup guide
export NEURON_SKIP_EFA_AFFINITY=${NEURON_SKIP_EFA_AFFINITY:-1}  # single-instance runs need no EFA
mkdir -p results logs

wait_ready() {
  for _ in $(seq 1 720); do  # up to 2 h for the first compile
    curl -sf localhost:8000/health >/dev/null && return 0
    sleep 10
  done
  echo "server did not come up" >&2; return 1
}

stop_server() { kill "$1" 2>/dev/null || true; wait "$1" 2>/dev/null || true; }

echo "== 1/4 offline sweep"
python bench_offline.py --tp "$TP" --max-tokens "$MAX_TOKENS" --tag "$TAG" 2>&1 | tee "logs/offline_$TAG.log"

echo "== 2/4 online sweep"
./serve.sh >"logs/serve_$TAG.log" 2>&1 & PID=$!
wait_ready
python bench_online.py --tag "$TAG" 2>&1 | tee "logs/online_$TAG.log"
stop_server $PID

echo "== 3/4 device profiles"
PROFILE=1 PROFILE_DIR="profiles/$TAG" ./serve.sh >"logs/serve_profile_$TAG.log" 2>&1 & PID=$!
wait_ready
python profile_device.py --profile-dir "profiles/$TAG" 2>&1 | tee "logs/profile_$TAG.log"
stop_server $PID

# One summary per length for the report (device time, collectives, engine busy, MFU).
for d in "profiles/$TAG"/len*; do
  neff=$(find "$d/neffs" -name '*.neff' ! -name 'barrier*' 2>/dev/null | head -1)
  ntff=$(find "$d" -name '*.ntff' | head -1)
  [ -n "$neff" ] && [ -n "$ntff" ] || continue
  neuron-explorer view -n "$neff" -s "$ntff" --output-format summary-json \
    --ignore-system-profile >"$d/summary.json" 2>/dev/null || rm -f "$d/summary.json"
done

echo "== 4/4 report"
python summarize.py --tp "$TP" --lnc "$LNC" --tag "$TAG"
