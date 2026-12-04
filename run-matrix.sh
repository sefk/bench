#!/bin/bash
# Benchmark every quantization variant of every model, one at a time.
#
# `lms load` cannot address a variant -- it only matches base model keys and
# silently loads whichever variant is "selected". The REST API can: passing
# "qwen/qwen3.6-27b@8bit" as the model id JIT-loads exactly that build. So the
# variant id goes straight to lmstudio-bench, whose own unload_all() drains
# resident models first. That matters because only one large model fits on
# 64 GB; loading a second trips LM Studio's guardrail with an HTTP 400.
#
# One invocation per variant, so a failure late in the matrix does not cost the
# results already collected.
#
# Power: this script never runs sudo. To measure energy, start the sampler
# yourself first and point POWER_LOG at it:
#
#   sudo powermetrics --samplers cpu_power,gpu_power -i 1000 -o /tmp/power.log &
#   POWER_LOG=/tmp/power.log ./run-matrix.sh
#   sudo pkill -INT powermetrics        # when done
#
# Leaving the sampler running before and after the benchmark is what makes the
# idle baseline available, so the reported energy can be given as an increment
# over doing nothing.

set -u
cd "$(dirname "$0")"

SIZES=${SIZES:-0,1000,4000,16000}
RUNS=${RUNS:-3}
# Each model is loaded with this context before it is timed. Left to load on
# demand, LM Studio gives it 8,192 tokens and the 16k row is rejected outright.
# Set CONTEXT_LENGTH= (empty) to keep the on-demand load.
CONTEXT_LENGTH=${CONTEXT_LENGTH-32768}
POWER_LOG=${POWER_LOG:-}
OUTDIR=${OUTDIR:-results/$(date +%F)}
BENCH=./lmstudio-bench

BENCH_ARGS=()
if [ -n "$POWER_LOG" ]; then
  if [ ! -e "$POWER_LOG" ]; then
    echo "power log $POWER_LOG does not exist -- start the sampler first:" >&2
    echo "  sudo powermetrics --samplers cpu_power,gpu_power -i 1000 -o $POWER_LOG &" >&2
    exit 1
  fi
  BENCH_ARGS+=(--power-log "$POWER_LOG")
else
  echo "NOT measuring power (set POWER_LOG=/path/to/log to measure)" >&2
fi
if [ -n "$CONTEXT_LENGTH" ]; then
  BENCH_ARGS+=(--context-length "$CONTEXT_LENGTH")
fi

# Fastest first, so results land early if the run is interrupted.
#
# Three models x two precisions, so the quantization question is answered
# across models rather than within one. Check `lms ls --variants` before
# editing: the REST API lists only base ids plus whatever is resident, so it
# cannot tell you which variants exist on disk.
#
# qwen3.8-27b@q4_k_m (llama.cpp GGUF) was benchmarked on 2026-08-14 but is no
# longer on disk, and LM Studio resolves a missing variant to whatever is
# resident rather than erroring -- so asking for it now silently benchmarks
# something else. lmstudio-bench checks the served model id and refuses, but
# the variant is left out here rather than relying on that.
# Smallest first, largest last. The 37.75 GB 8-bit MoE needs more free memory
# than this machine reliably has late in a session, and running it last gives
# the most chance of it being measured under fair conditions. Every row records
# free RAM either side of its timing so a memory-starved row is visible rather
# than silently slow.
VARIANTS=(
  "fm:system"
  "openai/gpt-oss-20b@mxfp4"
  "qwen/qwen3.6-27b@4bit"
  "qwen/qwen3.8-27b@4bit"
  "qwen/qwen3.6-35b-a3b@4bit"
  "qwen/qwen3.6-27b@8bit"
  "qwen/qwen3.8-27b@8bit"
  "qwen/qwen3.6-35b-a3b@8bit"
)

mkdir -p "$OUTDIR"
echo "matrix: ${#VARIANTS[@]} variants, sizes=$SIZES runs=$RUNS -> $OUTDIR"

for variant in "${VARIANTS[@]}"; do
  slug="$(echo "$variant" | sed 's|.*/||; s|:|-|; s|@|-|')"
  echo ""
  echo "=== $variant -> $OUTDIR/$slug.json ==="
  start=$(date +%s)

  if $BENCH "$variant" "${BENCH_ARGS[@]+"${BENCH_ARGS[@]}"}" \
      -s "$SIZES" -n "$RUNS" --json \
      > "$OUTDIR/$slug.json" 2> "$OUTDIR/$slug.log"; then
    rows=$(python3 -c "import json;print(len(json.load(open('$OUTDIR/$slug.json'))))" 2>/dev/null || echo 0)
    echo "  done in $(( ($(date +%s) - start) / 60 ))m, $rows rows"
    grep -E "failed|SKIPPED|WARNING" "$OUTDIR/$slug.log" | sed 's/^/  /'
  else
    echo "  FAILED -- see $OUTDIR/$slug.log"
    tail -3 "$OUTDIR/$slug.log" | sed 's/^/  /'
  fi
done

lms unload --all >/dev/null 2>&1
echo ""
echo "matrix complete -> $OUTDIR"
