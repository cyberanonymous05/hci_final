#!/usr/bin/env bash
# Remaining queue at --workers 20 (cached path cap is MAX_CACHE_THREADS=20).
#
# Baseline to beat, measured on the in-flight multi-task run at --workers 12:
# unfrozen epochs 86-124s, mean ~105s. The short probes at the end are the clean
# comparison -- same config as results/eager/sched_e08.json, which ran at 12
# workers, differing only in thread count.
#
# Whether this helps is an open question rather than a claim: the loader was
# using 7.6 of 24 cores across 12 threads, i.e. threads idle ~37% of the time
# waiting on memmap page-ins from the overlay filesystem, not starved of CPU.
# If the bottleneck is I/O, more threads buy nothing. Measuring settles it.
set -u
cd "$(dirname "$0")/.."
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

WORKERS=20

wait_for () {
  # Zombies satisfy `kill -0` because the PID slot survives, and this
  # container's PID 1 does not reap orphans -- a kill -0 loop here waits on a
  # process that exited hours ago. Read the state letter instead.
  local pid=$1
  while [[ -e "/proc/${pid}" ]]; do
    local state
    state=$(awk '{print $3}' "/proc/${pid}/stat" 2>/dev/null || echo Z)
    [[ "${state}" == "Z" ]] && break
    sleep 20
  done
}

WAIT_PID="${1:-}"
if [[ -n "${WAIT_PID}" ]]; then
  echo "waiting for in-flight multitask (pid ${WAIT_PID}) @ $(date -u +%H:%M:%S)"
  wait_for "${WAIT_PID}"
  echo "in-flight run finished @ $(date -u +%H:%M:%S)"
fi

run () {
  local name=$1 out=$2; shift 2
  if [[ -f "${out}" ]]; then echo "=== SKIP ${name}: exists ==="; return 0; fi
  echo "=== ${name} (workers ${WORKERS}) @ $(date -u +%H:%M:%S) ==="
  python -m eager.gpu_train "$@" --workers "${WORKERS}" --out "${out}"
  local rc=$?; local when; when=$(date -u +%H:%M:%S)
  [[ ${rc} -eq 0 ]] && echo "=== ${name} OK @ ${when} ===" \
                    || echo "=== ${name} FAILED rc=${rc} @ ${when} ==="
  return 0
}

# Short probes first: cheapest, and the only clean workers-12-vs-20 comparison
# available (same config as sched_e08.json).
run "probe 6ep" results/eager/sched_e06.json \
    --dimension Engagement --frames 32 --image-size 224 --batch-size 32 \
    --epochs 6 --freeze-epochs 2 --seeds 1 --cache
run "probe 4ep" results/eager/sched_e04.json \
    --dimension Engagement --frames 32 --image-size 224 --batch-size 32 \
    --epochs 4 --freeze-epochs 2 --seeds 1 --cache

# Pooled Train+Validation: the only remaining lever aimed at the actual binding
# constraint (5,358 clips -> 6,787, +27%).
run "pooled Train+Val @8ep x3" results/eager/gpu_train_engagement_pooled_e8_x3.json \
    --dimension Engagement --frames 32 --image-size 224 --batch-size 32 \
    --epochs 8 --freeze-epochs 3 --seeds 3 --cache --pool-train-val

# Transfer vs regularisation control, kept at 40 epochs: it is the counterfactual
# for the 40-epoch single-task Frustration number (+0.007) and has to share that
# schedule to answer the question.
run "control: regularised Frustration" results/eager/frustration_regularised_control.json \
    --dimension Frustration --frames 32 --image-size 224 --batch-size 32 \
    --epochs 40 --freeze-epochs 10 --weight-decay 0.1 --label-smoothing 0.2 \
    --subject-val --seeds 1 --cache

echo "REST_COMPLETE @ $(date -u +%H:%M:%S)"
