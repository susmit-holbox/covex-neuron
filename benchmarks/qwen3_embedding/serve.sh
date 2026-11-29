#!/usr/bin/env bash
# Start a Qwen3-Embedding-8B server for bench_online.py / profile_device.py.
#
#   TP=8 LNC=1 ./serve.sh                 # plain server
#   PROFILE=1 TP=8 LNC=1 ./serve.sh       # + /start_profile and /stop_profile
#   EXTRA_NEURON_CONFIG='"max_prefills_per_batch": 4,' ./serve.sh   # packing branches
#
# Each TAG gets its own compile cache so experiments never share NEFFs
# (repo CLAUDE.md: give each experiment its own VLLM_CACHE_ROOT).
set -euo pipefail

MODEL=${MODEL:-Qwen/Qwen3-Embedding-8B}
TP=${TP:-8}
LNC=${LNC:-1}
MAX_TOKENS=${MAX_TOKENS:-2048}
MAX_NUM_SEQS=${MAX_NUM_SEQS:-4}
PORT=${PORT:-8000}
TAG=${TAG:-main}
PROFILE=${PROFILE:-0}
PROFILE_DIR=${PROFILE_DIR:-$(dirname "$0")/profiles/$TAG}
EXTRA_NEURON_CONFIG=${EXTRA_NEURON_CONFIG:-}

export NEURON_LOGICAL_NC_CONFIG=$LNC
export VLLM_CACHE_ROOT=${VLLM_CACHE_ROOT:-$HOME/.cache/vllm-exp/$TAG}
export NEURON_SKIP_EFA_AFFINITY=${NEURON_SKIP_EFA_AFFINITY:-1}

# Buckets up to MAX_TOKENS; the largest must equal --max-num-batched-tokens.
BUCKETS=$(python3 -c "print([b for b in [128,256,512,1024,2048,4096] if b <= $MAX_TOKENS])")
NEURON_CONFIG="{${EXTRA_NEURON_CONFIG} \"num_batched_tokens_buckets\": $BUCKETS, \"num_seqs_buckets\": [$MAX_NUM_SEQS]}"

PROFILE_ARGS=()
if [[ "$PROFILE" == "1" ]]; then
  mkdir -p "$PROFILE_DIR"
  # neuron_cores: [0] = rank 0 only (all ranks run the same graph under TP).
  ADDITIONAL="{\"neuron_config\": $NEURON_CONFIG, \"neuron_profiler\": {\"activities\": [\"device_profile\", \"system_profile\"], \"neuron_cores\": [0], \"output_dir\": \"$PROFILE_DIR\"}}"
  PROFILE_ARGS=(--profiler-config '{"profiler": "cuda"}')
else
  ADDITIONAL="{\"neuron_config\": $NEURON_CONFIG}"
fi

echo "serve: model=$MODEL tp=$TP lnc=$LNC buckets=$BUCKETS cache=$VLLM_CACHE_ROOT profile=$PROFILE"
exec vllm serve "$MODEL" \
  --runner pooling \
  --dtype bfloat16 \
  --tensor-parallel-size "$TP" \
  --max-model-len "$MAX_TOKENS" \
  --max-num-batched-tokens "$MAX_TOKENS" \
  --max-num-seqs "$MAX_NUM_SEQS" \
  --no-enable-prefix-caching \
  --port "$PORT" \
  "${PROFILE_ARGS[@]}" \
  --additional-config "$ADDITIONAL"
