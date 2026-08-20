#!/usr/bin/env bash
# Overnight queue, reordered after the first A/B result.
#
# Face cropping LOST on Engagement: 50.78% for one cropped seed against a
# 51.46-54.43 whole-frame range over three seeds. The likely cause is that
# face_crop.py's similarity transform normalises away head roll, camera distance
# and position in frame -- which for Engagement are signal (leaning in vs
# slumping back), not nuisance.
#
# That makes committing 6+ hours to two 3-seed cropped runs a bad bet. Instead:
# probe both input regimes at one seed (~1h each), then spend the remaining
# budget on three seeds of whichever wins. Confusion and Frustration are facial
# rather than postural, so cropping may still win for them even though it lost
# for Engagement -- and multitask reports all four dimensions from one run, which
# is what makes the cheap probe informative enough to decide on.
set -u
cd "$(dirname "$0")/.."

# InceptionResnetV1 is 23.5M params against ResNet-18's 11.7M, with much larger
# intermediate activations, and each step pushes batch*32 frames through the
# encoder. At --batch-size 32 it OOMs on a 24 GB card; the earlier working
# facenet run used 16, so match that rather than rediscovering it at 3am.
BATCH_RESNET=32
BATCH_FACENET=16

# Long multi-hour runs fragment the allocator; expandable segments let it hand
# back and reuse blocks instead of failing on a 252 MiB request with 45 MiB free,
# which is precisely how the VGGFace2 arm died.
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

AB_PID="${1:-}"
if [[ -n "${AB_PID}" ]]; then
  echo "waiting for A/B (pid ${AB_PID}) @ $(date -u +%H:%M:%S)"
  while kill -0 "${AB_PID}" 2>/dev/null; do sleep 30; done
  echo "A/B finished @ $(date -u +%H:%M:%S)"
fi

run () {
  local name=$1 out=$2 seeds=$3 batch=$4; shift 4
  if [[ -f "${out}" ]]; then
    echo "=== SKIP ${name}: ${out} exists ==="
    return 0
  fi
  echo "=== ${name} (${seeds} seed/s, batch ${batch}) @ $(date -u +%H:%M:%S) ==="
  python -m eager.gpu_train --multitask \
      --frames 32 --image-size 224 --batch-size "${batch}" \
      --epochs 40 --freeze-epochs 3 --seeds "${seeds}" \
      --cache "$@" --out "${out}"
  # Capture BEFORE anything else runs: a $(date) substitution inside the echo
  # resets $?, which reported the VGGFace2 OOM as "exit 0" and would have hidden
  # every failure tonight.
  local rc=$?
  local when; when=$(date -u +%H:%M:%S)
  if [[ ${rc} -eq 0 ]]; then
    echo "=== ${name} OK @ ${when} ==="
  else
    echo "=== ${name} FAILED rc=${rc} @ ${when} ==="
  fi
  return 0   # one failure must not end the night
}

# --- stage 1: one seed each, all four dimensions, both input regimes ---------
run "probe: face-crop"   results/eager/mt_probe_facecrop.json   1 "${BATCH_RESNET}" --face-crop
run "probe: whole-frame" results/eager/mt_probe_wholeframe.json 1 "${BATCH_RESNET}"

# --- stage 2: three seeds of whichever probe won on mean QWK ----------------
# Mean QWK over the four dimensions, not accuracy: three of them are 79-95%
# single-class, so an accuracy-based choice would be decided by how well the
# majority class was reproduced.
WINNER=$(python - <<'PY'
import json
def mean_qwk(p):
    try:
        d = json.load(open(p))
    except Exception:
        return None
    v = [m["test_qwk_mean"] for m in d["per_dimension"].values()]
    return sum(v) / len(v)
fc = mean_qwk("results/eager/mt_probe_facecrop.json")
wf = mean_qwk("results/eager/mt_probe_wholeframe.json")
# Whole-frame wins ties and wins when a probe failed: it is the regime every
# already-reported result used.
print("facecrop" if (fc is not None and (wf is None or fc > wf)) else "wholeframe")
PY
)
echo "=== stage-2 winner: ${WINNER} @ $(date -u +%H:%M:%S) ==="

CROP_FLAG=()
[[ "${WINNER}" == "facecrop" ]] && CROP_FLAG=(--face-crop)

run "final: ${WINNER} x3" results/eager/gpu_train_multitask_final.json 3 \
    "${BATCH_RESNET}" "${CROP_FLAG[@]+"${CROP_FLAG[@]}"}"

# --- stage 3: face-pretrained encoder, same regime, if the night allows -----
run "facenet: ${WINNER} x3" results/eager/gpu_train_multitask_facenet.json 3 \
    "${BATCH_FACENET}" --encoder-arch facenet "${CROP_FLAG[@]+"${CROP_FLAG[@]}"}"

echo "OVERNIGHT_QUEUE_COMPLETE @ $(date -u +%H:%M:%S)"
