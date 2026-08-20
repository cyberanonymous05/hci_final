"""Face localisation and alignment for the deep arm.

Measured on DAiSEE (12 sampled Train clips, all 640x480): the subject's face
occupies **4.8% of the frame area**, so a whole-frame 224x224 tensor renders the
face at roughly 49x49 px and spends the other ~95% of its pixels on the room
behind the subject. Three things in `results/eager/` follow from that:

  * The deep arm plateaus ~11 points under a published ResNet+TCN of the same
    family (53.1% vs 63.9%). Published DAiSEE pipelines crop faces first.

  * The face-pretrained encoder *lost* to ImageNet (51.4% vs 53.1%), which reads
    as "face pretraining does not help here" but is more likely an artifact of
    the input: InceptionResnetV1/VGGFace2 is trained on tight MTCNN-aligned
    crops, and an uncropped room is outside its training distribution entirely.
    The comparison never actually handed it a face.

  * Background is the most corpus-specific content in a frame, so a model
    spending most of its capacity there cannot transfer across datasets. The
    StudentEngagement cross-dataset run came out at ROC-AUC 0.546 -- chance.

What this module does is a *similarity transform*, not just a box crop: the eye
line is rotated level and scaled to a fixed interocular distance, so the
eyebrows, eyes and mouth land in the same place in every output frame. The
regions that carry the four labelled states -- brow lowering for Confusion and
Frustration, eye opening and gaze for Engagement, mouth and jaw for Boredom --
therefore occupy consistent pixels across subjects, and the encoder does not
have to spend capacity learning that a mouth can be anywhere in the frame.

**The transform is computed once per clip and applied to every frame of it.**
That distinction matters and is easy to get wrong. Aligning each frame
independently would re-centre the head on every frame and erase exactly the
signal the temporal head exists to read: looking away, slumping and nodding are
head *motion*, and per-frame alignment subtracts it out. One transform per clip
normalises where the subject sits relative to the camera while leaving their
movement within the clip intact.

Cropping is opt-in (`--face-crop`) and writes to its own cache directory, so the
uncropped runs already reported stay reproducible and the two are comparable.
"""
from __future__ import annotations

import threading

import numpy as np

# --- MediaPipe FaceMesh landmark indices -----------------------------------
# Eye corners rather than iris centres: the iris points (468+) are only present
# when the graph is built with refine_landmarks, and corners are stable under
# blinks, which the iris is not.
EYE_A = (33, 133)      # image-left eye: outer, inner corner
EYE_B = (362, 263)     # image-right eye: inner, outer corner
MOUTH = (61, 291)      # mouth corners
BROWS = (70, 63, 105, 66, 107, 336, 296, 334, 293, 300)

# --- Canonical output layout ------------------------------------------------
# Fractions of the output square. Interocular distance is the scale reference
# because it is the most reliably measurable distance on a face and is roughly
# subject-invariant. With eyes at 0.40 and 0.30 interocular, a typical face puts
# the brows near y=0.24 and the chin near y=0.85 -- the whole expressive region
# inside the frame with a little room for head movement, which a face-filling
# crop would clip on the frames where the subject leans.
EYE_Y = 0.40
INTEROCULAR = 0.30

# Frames actually run through the detector per clip. The head is near-static
# over 10 s, so more probes buy precision the median already provides.
N_PROBES = 5

_MODEL_PATH = "model/face_landmarker.task"
_local = threading.local()


def _detector():
    """One MediaPipe graph per thread.

    The cache builder fans out over a ThreadPoolExecutor and a MediaPipe task
    object is not safe to share across threads; a thread-local keeps one graph
    per worker rather than paying construction on every clip.
    """
    d = getattr(_local, "detector", None)
    if d is None:
        from mediapipe.tasks import python as mpp
        from mediapipe.tasks.python import vision

        d = vision.FaceLandmarker.create_from_options(
            vision.FaceLandmarkerOptions(
                base_options=mpp.BaseOptions(model_asset_path=_MODEL_PATH),
                num_faces=1))
        _local.detector = d
    return d


def landmarks(frame) -> np.ndarray | None:
    """All face landmarks for one BGR frame as pixel-space [N,2], or None."""
    import cv2
    import mediapipe as mp

    h, w = frame.shape[:2]
    img = mp.Image(image_format=mp.ImageFormat.SRGB,
                   data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    res = _detector().detect(img)
    if not res.face_landmarks:
        return None
    return np.array([[p.x * w, p.y * h] for p in res.face_landmarks[0]])


def _anchors(pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Eye centres, the two points the similarity transform is fitted on."""
    return pts[list(EYE_A)].mean(axis=0), pts[list(EYE_B)].mean(axis=0)


def clip_transform(frames: list, size: int) -> tuple[np.ndarray | None, bool]:
    """One 2x3 affine matrix aligning a whole clip's face to the canonical
    layout, plus whether a face was actually found.

    Returns (None, False) when no probe frame yields a face; the caller falls
    back to a centre crop. That count is reported by the cache builder rather
    than swallowed: it bounds how much of a cropped-cache result is actually
    about aligned faces.
    """
    import cv2

    probe_idx = np.unique(np.linspace(0, len(frames) - 1,
                                      num=min(N_PROBES, len(frames))).astype(int))
    found = [p for p in (landmarks(frames[i]) for i in probe_idx) if p is not None]
    if not found:
        return None, False

    # Median across probes, not mean: one frame where the detector clips the
    # hull or latches onto a face in the background should not move the frame
    # of reference for the whole clip.
    pts = np.median(np.stack(found), axis=0)
    eye_a, eye_b = _anchors(pts)

    d = eye_b - eye_a
    dist = float(np.hypot(*d))
    if dist < 1e-3:                      # degenerate detection; treat as a miss
        return None, False

    angle = float(np.degrees(np.arctan2(d[1], d[0])))
    scale = (INTEROCULAR * size) / dist
    centre = tuple(((eye_a + eye_b) / 2).tolist())

    M = cv2.getRotationMatrix2D(centre, angle, scale)
    # Rotation is about the eye midpoint; shift that midpoint to where the
    # canonical layout wants it.
    M[0, 2] += size / 2 - centre[0]
    M[1, 2] += EYE_Y * size - centre[1]
    return M, True


def crop_frames(frames: list, size: int) -> tuple[list, bool]:
    """Align every frame of a clip with the clip's shared transform, output
    `size` x `size`."""
    import cv2

    M, ok = clip_transform(frames, size)
    if not ok:
        # No face: the largest centred square, which is what the uncropped path
        # effectively fed the model anyway.
        h, w = frames[0].shape[:2]
        s = min(h, w)
        x0, y0 = (w - s) // 2, (h - s) // 2
        return [cv2.resize(f[y0:y0 + s, x0:x0 + s], (size, size))
                for f in frames], False

    # BORDER_REPLICATE, not a black fill: when the subject sits near the frame
    # edge the transform reaches outside the source, and a hard black wedge is
    # a high-contrast artifact the encoder will happily latch onto.
    return [cv2.warpAffine(f, M, (size, size), flags=cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_REPLICATE)
            for f in frames], True
