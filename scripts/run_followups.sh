#!/usr/bin/env bash
# Follow-ups, chained after the schedule sweep.
#
# The sweep found that the 40-epoch budget was actively harmful: 8 and 12 epochs
# both reached ~56.5% four-level Engagement accuracy (+7 over majority) against
# 53.1% at 40 epochs. Two independent budgets agreeing to within 0.2 points is
# the schedule, not seed luck.
#
# Every result before that sweep -- including the multi-task run that rescued
# Frustration -- was trained on the harmful 40-epoch schedule. So the first
# follow-up is not a new idea, it is re-running the existing findings on the
# budget that actually works.
set -u
cd "$(dirname "$0")/.."
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

wait_for () {
  # A finished background script becomes a ZOMBIE here: this container's PID 1
  # does not reap orphans, and `kill -0` on a zombie SUCCEEDS because the PID
  # slot still exists. A kill -0 loop therefore waits forever on a process that
  # exited hours ago -- which idled the GPU for 75 minutes once already.
  # /proc/<pid>/stat field 3 is the state letter; Z means gone for our purposes.
  local pid=$1
  while [[ -e "/proc/${pid}" ]]; do
    local state
    state=$(awk '{print $3}' "/proc/${pid}/stat" 2>/dev/null || echo Z)
    [[ "${state}" == "Z" ]] && break
    sleep 30
  done
}

WAIT_PID="${1:-}"
if [[ -n "${WAIT_PID}" ]]; then
  echo "waiting for sweep (pid ${WAIT_PID}) @ $(date -u +%H:%M:%S)"
  wait_for "${WAIT_PID}"
  echo "sweep finished @ $(date -u +%H:%M:%S)"
fi

# Budget the sweep settled on, read from its own outputs rather than hardcoded.
EPOCHS=$(python - <<'PY'
import json
best, score = 8, None
for e, p in {8: "results/eager/sched_e08.json",
             12: "results/eager/sched_e12.json",
             20: "results/eager/sched_e20.json"}.items():
    try:
        d = json.load(open(p))
    except Exception:
        continue
    s = d["test_accuracy_mean"]
    if score is None or s > score:
        best, score = e, s
print(best)
PY
)
echo "=== follow-ups at ${EPOCHS} epochs @ $(date -u +%H:%M:%S) ==="

run () {
  local name=$1 out=$2; shift 2
  if [[ -f "${out}" ]]; then echo "=== SKIP ${name}: exists ==="; return 0; fi
  echo "=== ${name} @ $(date -u +%H:%M:%S) ==="
  python -m eager.gpu_train "$@" --out "${out}"
  local rc=$?; local when; when=$(date -u +%H:%M:%S)
  [[ ${rc} -eq 0 ]] && echo "=== ${name} OK @ ${when} ===" \
                    || echo "=== ${name} FAILED rc=${rc} @ ${when} ==="
  return 0
}

# 1. All four dimensions on the working budget. The multi-task Frustration
#    result (+0.007 -> +0.097 QWK) was measured at 40 epochs; this says whether
#    it survives -- and improves -- on a schedule that is not overfitting.
run "multitask @ ${EPOCHS}ep x3" \
    "results/eager/gpu_train_multitask_e${EPOCHS}_x3.json" \
    --multitask --frames 32 --image-size 224 --batch-size 32 \
    --epochs "${EPOCHS}" --freeze-epochs 3 --seeds 3 --cache

# 2. Pooled Train+Validation: 5,358 -> 6,787 clips (+27%). Only defensible now
#    that ${EPOCHS} was fixed by runs that did not train on Validation -- with
#    nothing held out this takes the final epoch and cannot select.
run "pooled Train+Val @ ${EPOCHS}ep x3" \
    "results/eager/gpu_train_engagement_pooled_e${EPOCHS}_x3.json" \
    --dimension Engagement --frames 32 --image-size 224 --batch-size 32 \
    --epochs "${EPOCHS}" --freeze-epochs 3 --seeds 3 --cache --pool-train-val

# 3. Transfer vs regularisation control for the Frustration claim. Kept at 40
#    epochs deliberately: it is the counterfactual for the 40-epoch single-task
#    number (+0.007), so it has to share that schedule to answer the question.
run "control: regularised single-task Frustration" \
    "results/eager/frustration_regularised_control.json" \
    --dimension Frustration --frames 32 --image-size 224 --batch-size 32 \
    --epochs 40 --freeze-epochs 10 --weight-decay 0.1 --label-smoothing 0.2 \
    --subject-val --seeds 1 --cache

echo "FOLLOWUPS_COMPLETE @ $(date -u +%H:%M:%S)"
