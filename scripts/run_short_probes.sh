#!/usr/bin/env bash
# Even shorter budgets. The sweep is monotone across 8/12/20/40 epochs
# (56.67 / 56.45 / 55.27 / 53.14), and the winning 8-epoch run selected epoch 2
# of 8 -- so the optimum plausibly sits below 8 and the sweep simply never
# looked there. Six minutes of GPU settles it.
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
  echo "waiting for follow-ups (pid ${WAIT_PID}) @ $(date -u +%H:%M:%S)"
  wait_for "${WAIT_PID}"
fi

for e in 4 6; do
  out="results/eager/sched_e0${e}.json"
  [[ -f "${out}" ]] && { echo "=== SKIP ${e}ep ==="; continue; }
  echo "=== epochs=${e} @ $(date -u +%H:%M:%S) ==="
  python -m eager.gpu_train --dimension Engagement \
      --frames 32 --image-size 224 --batch-size 32 \
      --epochs "${e}" --freeze-epochs 2 --seeds 1 --cache --out "${out}"
  rc=$?; when=$(date -u +%H:%M:%S)
  [[ ${rc} -eq 0 ]] && echo "=== ${e}ep OK @ ${when} ===" || echo "=== ${e}ep FAILED rc=${rc} @ ${when} ==="
done
echo "SHORT_PROBES_COMPLETE @ $(date -u +%H:%M:%S)"
