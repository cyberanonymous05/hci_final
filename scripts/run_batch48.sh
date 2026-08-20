#!/usr/bin/env bash
# Batch-48 test, then the remaining comparisons.
#
# Two questions, deliberately separated:
#
#   1. Does batch 48 fit, and is it faster? Measured on a 6-epoch probe, whose
#      batch-32 twin (results/eager/sched_e08.json, ~90s/epoch) is already on
#      disk. If it OOMs the script falls back to batch 32 rather than dying and
#      taking the rest of the queue with it.
#
#   2. Everything after stays at batch 32 ON PURPOSE. The pooled run is compared
#      against non-pooled at batch 32, and the control against a 40-epoch
#      single-task Frustration run at batch 32. Batch size changes the number of
#      optimizer steps per epoch (167 -> 111) and the effective LR schedule, so
#      a batch-48 pooled run would answer a different question than the one it
#      exists to answer.
set -u
cd "$(dirname "$0")/.."
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

wait_for () {
  # Zombies satisfy `kill -0` (the PID slot survives and this container's PID 1
  # does not reap orphans), so read the state letter from /proc instead.
  local pid=$1
  while [[ -e "/proc/${pid}" ]]; do
    local s; s=$(awk '{print $3}' "/proc/${pid}/stat" 2>/dev/null || echo Z)
    [[ "${s}" == "Z" ]] && break
    sleep 20
  done
}

WAIT_PID="${1:-}"
if [[ -n "${WAIT_PID}" ]]; then
  echo "waiting for pid ${WAIT_PID} @ $(date -u +%H:%M:%S)"
  wait_for "${WAIT_PID}"
  echo "clear @ $(date -u +%H:%M:%S)"
fi

echo "=== batch-48 probe (6 epochs, workers 20) @ $(date -u +%H:%M:%S) ==="
python -m eager.gpu_train --dimension Engagement \
    --frames 32 --image-size 224 --batch-size 48 --workers 20 \
    --epochs 6 --freeze-epochs 2 --seeds 1 --cache \
    --out results/eager/sched_e06_b48.json
RC=$?
if [[ ${RC} -ne 0 ]]; then
  echo "=== batch 48 FAILED rc=${RC} (likely OOM) -- falling back to 32 @ $(date -u +%H:%M:%S) ==="
  python -m eager.gpu_train --dimension Engagement \
      --frames 32 --image-size 224 --batch-size 32 --workers 20 \
      --epochs 6 --freeze-epochs 2 --seeds 1 --cache \
      --out results/eager/sched_e06.json
else
  echo "=== batch 48 OK @ $(date -u +%H:%M:%S) ==="
fi

run () {
  local name=$1 out=$2; shift 2
  if [[ -f "${out}" ]]; then echo "=== SKIP ${name} ==="; return 0; fi
  echo "=== ${name} @ $(date -u +%H:%M:%S) ==="
  python -m eager.gpu_train "$@" --workers 20 --out "${out}"
  local rc=$?; local w; w=$(date -u +%H:%M:%S)
  [[ ${rc} -eq 0 ]] && echo "=== ${name} OK @ ${w} ===" \
                    || echo "=== ${name} FAILED rc=${rc} @ ${w} ==="
  return 0
}

run "pooled Train+Val @8ep x3 (batch 32, for comparability)" \
    results/eager/gpu_train_engagement_pooled_e8_x3.json \
    --dimension Engagement --frames 32 --image-size 224 --batch-size 32 \
    --epochs 8 --freeze-epochs 3 --seeds 3 --cache --pool-train-val

run "control: regularised Frustration (batch 32, for comparability)" \
    results/eager/frustration_regularised_control.json \
    --dimension Frustration --frames 32 --image-size 224 --batch-size 32 \
    --epochs 40 --freeze-epochs 10 --weight-decay 0.1 --label-smoothing 0.2 \
    --subject-val --seeds 1 --cache

echo "BATCH48_QUEUE_COMPLETE @ $(date -u +%H:%M:%S)"
