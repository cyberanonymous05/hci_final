#!/usr/bin/env bash
# Face-crop A/B, run back to back so the GPU is never idle between them.
#
# Both arms are the same config the uncropped runs already in results/eager/
# used (frames 32, 224 px, 40 epochs, ordinal head), changing only --face-crop,
# so each is a clean one-variable comparison against its own baseline:
#
#   gpu_train_fullscale.json  53.14%  ImageNet, whole frame
#   gpu_train_facenet.json    51.38%  VGGFace2, whole frame
#
# One seed each: this is a go/no-go read on whether cropping is worth the
# 3-seed runs across all four dimensions, not a final number.
set -u
cd "$(dirname "$0")/.."

run () {
  local name=$1 arch=$2 out=$3
  echo "=== ${name} @ $(date -u +%H:%M:%S) ==="
  python -m eager.gpu_train --dimension Engagement \
      --encoder-arch "${arch}" \
      --frames 32 --image-size 224 --batch-size 32 \
      --epochs 40 --freeze-epochs 3 --seeds 1 \
      --cache --face-crop \
      --out "${out}" --overwrite
  echo "=== ${name} done @ $(date -u +%H:%M:%S) (exit $?) ==="
}

run "ImageNet + face-crop" resnet18 results/eager/gpu_train_Engagement_fc_imagenet.json
run "VGGFace2 + face-crop" facenet  results/eager/gpu_train_Engagement_fc_facenet.json

echo "ALL_AB_RUNS_COMPLETE"
