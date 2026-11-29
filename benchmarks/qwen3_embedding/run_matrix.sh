#!/usr/bin/env bash
# Packing A/B on one Trn2 instance: code variant x chips x prompts per step.
#
#   cp -r benchmarks/qwen3_embedding ~/bench && cd ~/bench
#   REPO=~/vllm-neuron REFS="main=<ref> susmit=<ref> fix=<ref>" ./run_matrix.sh
#
# Runs from a COPY of this folder, because it switches the fork installed in
# editable mode at $REPO between variants with `git checkout`. Per config:
#   offline sweep (end-to-end TPS, saved embeddings)
#   -> embedding check against the same-chips main run (packed runs only)
# then, for the SERVE configs, one profiling server each:
#   online latency sweep -> device profiles (chip-only TPS) -> summaries.
# Each variant+TP has its own compile cache, shared across prompts-per-step
# values, so 8/step reuses the graphs 4/step compiled. A failing config is
# logged and skipped; logs/matrix_timeline.log records start/end times.
set -uo pipefail
cd "$(dirname "$0")"

REPO=${REPO:-$HOME/vllm-neuron}
REFS=${REFS:?set REFS=\"main=<ref> fix=<ref> ...\"}
export LNC=${LNC:-2} MAX_TOKENS=${MAX_TOKENS:-2048}
export NEURON_LOGICAL_NC_CONFIG=$LNC
export TORCH_DEVICE_BACKEND_AUTOLOAD=0
export NEURON_SKIP_EFA_AFFINITY=${NEURON_SKIP_EFA_AFFINITY:-1}

# "variant tp per_step", in run order. main first: it is every check's reference.
OFFLINE=${OFFLINE:-"main,8,1 fix,8,4 susmit,8,4 fix,8,2 fix,8,8 main,4,1 fix,4,4"}
SERVE=${SERVE:-"main,8,1 fix,8,4 fix,8,8 main,4,1 fix,4,4"}

declare -A REF
for kv in $REFS; do REF[${kv%%=*}]=${kv#*=}; done
mkdir -p results logs profiles
TIMELINE=logs/matrix_timeline.log

log() { echo "$(date -u +%FT%TZ) $*" | tee -a "$TIMELINE"; }
tag_of() { echo "$1-tp$2-b$3"; }
seqs_of() { echo $(( $1 > 4 ? $1 : 4 )); }

use_variant() {
  local ref=${REF[$1]:?no ref for variant $1}
  git -C "$REPO" checkout -q "$ref" || return 1
  log "variant $1 -> $(git -C "$REPO" log --oneline -1)"
}

cache_of() { echo "$HOME/.cache/vllm-exp/$1-tp$2"; }

wait_ready() {
  for _ in $(seq 1 720); do  # up to 2 h for a first compile
    curl -sf localhost:8000/health >/dev/null && return 0
    kill -0 "$1" 2>/dev/null || return 1
    sleep 10
  done
  return 1
}

stop_server() { kill "$1" 2>/dev/null || true; wait "$1" 2>/dev/null || true; }

run_offline() {
  local v=$1 tp=$2 b=$3 tag; tag=$(tag_of "$v" "$tp" "$b")
  local pack=(); [ "$b" -gt 1 ] && pack=(--max-prefills-per-batch "$b")
  use_variant "$v" || { log "SKIP $tag: checkout failed"; return; }
  log "offline $tag start"
  if VLLM_CACHE_ROOT=$(cache_of "$v" "$tp") python bench_offline.py --tp "$tp" \
      --max-tokens "$MAX_TOKENS" --max-num-seqs "$(seqs_of "$b")" --tag "$tag" \
      --variant "$v" "${pack[@]}" >"logs/offline_$tag.log" 2>&1; then
    log "offline $tag done: $(grep -c '^len=' "logs/offline_$tag.log") lengths"
  else
    log "offline $tag FAILED (see logs/offline_$tag.log)"; return
  fi
  local ref; ref=$(tag_of main "$tp" 1)
  if [ "$tag" != "$ref" ]; then
    python check_embeddings.py "$ref" "$tag" >"logs/check_$tag.log" 2>&1
    log "check $tag vs $ref: $(tail -1 "logs/check_$tag.log")"
  fi
}

run_serve() {
  local v=$1 tp=$2 b=$3 tag pid; tag=$(tag_of "$v" "$tp" "$b")
  local extra=""; [ "$b" -gt 1 ] && extra="\"max_prefills_per_batch\": $b,"
  use_variant "$v" || { log "SKIP serve $tag: checkout failed"; return; }
  log "serve $tag start"
  TAG=$tag TP=$tp MAX_NUM_SEQS=$(seqs_of "$b") EXTRA_NEURON_CONFIG=$extra PROFILE=1 \
    PROFILE_DIR="profiles/$tag" VLLM_CACHE_ROOT=$(cache_of "$v" "$tp") \
    ./serve.sh >"logs/serve_$tag.log" 2>&1 & pid=$!
  if ! wait_ready "$pid"; then
    log "serve $tag FAILED to start (see logs/serve_$tag.log)"; stop_server "$pid"; return
  fi
  python bench_online.py --tag "$tag" >"logs/online_$tag.log" 2>&1 \
    || log "online $tag FAILED"
  python profile_device.py --profile-dir "profiles/$tag" --batch "$b" \
    >"logs/profile_$tag.log" 2>&1 || log "profile $tag FAILED"
  stop_server "$pid"
  for d in "profiles/$tag"/len*; do
    [ -d "$d" ] || continue
    local neff ntff
    neff=$(find "$d/neffs" -name '*.neff' ! -name 'barrier*' 2>/dev/null | head -1)
    ntff=$(find "$d" -name '*.ntff' | head -1)
    [ -n "$neff" ] && [ -n "$ntff" ] || continue
    neuron-explorer view -n "$neff" -s "$ntff" --output-format summary-json \
      --ignore-system-profile >"$d/summary.json" 2>/dev/null || rm -f "$d/summary.json"
  done
  log "serve $tag done"
}

log "matrix start: OFFLINE=[$OFFLINE] SERVE=[$SERVE]"
for c in $OFFLINE; do IFS=, read -r v tp b <<<"$c"; run_offline "$v" "$tp" "$b"; done
for c in $SERVE; do IFS=, read -r v tp b <<<"$c"; run_serve "$v" "$tp" "$b"; done
python compare.py >"logs/compare.log" 2>&1 && log "compare: results/matrix.md"
log "matrix end"
