#!/usr/bin/env bash
# Control for the multi-task Frustration result.
#
# The finding: single-task Frustration sits at QWK +0.007 +/-0.005 (three seeds,
# i.e. exactly nothing), and four ordinal heads on one shared encoder take it to
# +0.097 +/-0.030. Non-overlapping at two standard deviations.
#
# Two explanations survive that measurement, and they support different claims:
#
#   A. TRANSFER -- gradients from Engagement/Boredom/Confusion shape a
#      representation the Frustration head can read, which single-task training
#      on a 78%-single-class target never discovers.
#
#   B. REGULARISATION -- four heads merely stop the encoder overfitting, and any
#      sufficient regulariser would do the same. Every seed peaked at epoch 1-6
#      of 40, so this is not a stretch.
#
# B is what a reviewer will ask about, and "multi-task transfer rescues the
# weakest dimension" is a much stronger claim than "this model was overfitting".
# This run trains single-task Frustration with the runbook's own anti-overfitting
# levers (weight decay 0.1, label smoothing 0.2, freeze-epochs 10, plus
# --subject-val so selection cannot touch the official Validation split). One
# seed is enough to discriminate: single-task Frustration's seed spread is
# +/-0.005, so anything near +0.097 would be unmissable.
#
#   stays ~0.00  -> regularisation alone does not do it; A holds
#   jumps to ~0.10 -> B is live, and the claim must be weakened accordingly
set -u
cd "$(dirname "$0")/.."

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

WAIT_PID="${1:-}"
if [[ -n "${WAIT_PID}" ]]; then
  echo "waiting for overnight queue (pid ${WAIT_PID}) @ $(date -u +%H:%M:%S)"
  while kill -0 "${WAIT_PID}" 2>/dev/null; do sleep 30; done
  echo "overnight queue finished @ $(date -u +%H:%M:%S)"
fi

OUT=results/eager/frustration_regularised_control.json
if [[ -f "${OUT}" ]]; then
  echo "=== SKIP control: ${OUT} exists ==="
else
  echo "=== control: single-task Frustration, heavily regularised @ $(date -u +%H:%M:%S) ==="
  python -m eager.gpu_train --dimension Frustration \
      --frames 32 --image-size 224 --batch-size 32 \
      --epochs 40 --freeze-epochs 10 \
      --weight-decay 0.1 --label-smoothing 0.2 --subject-val \
      --seeds 1 --cache --out "${OUT}"
  rc=$?
  when=$(date -u +%H:%M:%S)
  [[ ${rc} -eq 0 ]] && echo "=== control OK @ ${when} ===" \
                    || echo "=== control FAILED rc=${rc} @ ${when} ==="
fi

echo "TRANSFER_CONTROL_COMPLETE @ $(date -u +%H:%M:%S)"
