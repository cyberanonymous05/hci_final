"""Extended real-face feature extraction: raw 468-point Face Mesh geometry plus
standard derived dynamics (eye-aspect-ratio, mouth-aspect-ratio, head pose).

Reuses model.features._get_landmarker() -- MediaPipe's FaceLandmarker always computes
face_landmarks internally to derive blendshapes, so this adds zero extra inference
cost over the existing extract_blendshapes() call; it just reads more of the same
result object.

Landmark index sets (EAR/MAR/pose correspondence points) follow the indices in common
use across MediaPipe Face Mesh -based head-pose/blink tutorials (e.g. Soukupova &
Cech's EAR formula applied to MediaPipe's eye contour points). Documented inline since
the specific indices are not otherwise derivable from the code.
"""
from __future__ import annotations

import numpy as np
import cv2

from model.features import _get_landmarker
import mediapipe as mp

N_LANDMARKS = 468

# Six-point eye contours (corner, upper x2, corner, lower x2), Soukupova & Cech order.
_LEFT_EYE = [362, 385, 387, 263, 373, 380]
_RIGHT_EYE = [33, 160, 158, 133, 153, 144]
# Mouth: horizontal corners + vertical center (outer lip).
_MOUTH_H = (61, 291)
_MOUTH_V = (13, 14)
# solvePnP correspondence set: nose tip, chin, left/right eye outer corner, left/right
# mouth corner -- the standard 6-point set for monocular head-pose estimation.
_POSE_LM_IDX = [1, 152, 33, 263, 61, 291]
_POSE_MODEL_3D = np.array([
    (0.0, 0.0, 0.0),        # nose tip
    (0.0, -63.6, -12.5),    # chin
    (-43.3, 32.7, -26.0),   # left eye outer corner
    (43.3, 32.7, -26.0),    # right eye outer corner
    (-28.9, -28.9, -24.1),  # left mouth corner
    (28.9, -28.9, -24.1),   # right mouth corner
], dtype=np.float64)  # generic anthropometric face model, millimetres


def _ear(pts):
    p1, p2, p3, p4, p5, p6 = pts
    vert = np.linalg.norm(p2 - p6) + np.linalg.norm(p3 - p5)
    horiz = 2.0 * np.linalg.norm(p1 - p4)
    return float(vert / horiz) if horiz > 1e-9 else 0.0


def _head_pose(landmarks_px, w, h):
    """Yaw/pitch/roll (degrees) via solvePnP against a generic 3D face model.

    Camera intrinsics are unknown (arbitrary webcam), so a standard approximation is
    used: focal length = image width, principal point = image centre, zero distortion.
    This is the usual assumption in this literature when a calibrated camera is not
    available -- absolute values are approximate, but pose *differences* over time
    (used downstream) are far less sensitive to this approximation than absolute pose.
    """
    img_pts = np.array([landmarks_px[i] for i in _POSE_LM_IDX], dtype=np.float64)
    focal = w
    cam_matrix = np.array([[focal, 0, w / 2], [0, focal, h / 2], [0, 0, 1]], dtype=np.float64)
    dist = np.zeros((4, 1))
    ok, rvec, _ = cv2.solvePnP(_POSE_MODEL_3D, img_pts, cam_matrix, dist,
                                flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        return 0.0, 0.0, 0.0
    rmat, _ = cv2.Rodrigues(rvec)
    sy = np.sqrt(rmat[0, 0] ** 2 + rmat[1, 0] ** 2)
    singular = sy < 1e-6
    if not singular:
        pitch = np.degrees(np.arctan2(rmat[2, 1], rmat[2, 2]))
        yaw = np.degrees(np.arctan2(-rmat[2, 0], sy))
        roll = np.degrees(np.arctan2(rmat[1, 0], rmat[0, 0]))
    else:
        pitch = np.degrees(np.arctan2(-rmat[1, 2], rmat[1, 1]))
        yaw = np.degrees(np.arctan2(-rmat[2, 0], sy))
        roll = 0.0
    # This 6-point correspondence set has a well-documented sign ambiguity that
    # reports a ~180-degree-off pitch for an upright frontal face; fold it back into
    # the physically meaningful [-90, 90] range.
    if pitch > 90:
        pitch -= 180
    elif pitch < -90:
        pitch += 180
    return float(yaw), float(pitch), float(roll)


def extract_face_features(image_bgr):
    """Returns a dict of real per-frame features, or None if no face was detected:
      blendshapes   [52]   float32 -- same as model.features.extract_blendshapes
      landmarks_norm [468,3] float32 -- (x,y,z) centred on the nose tip and scaled by
                    inter-ocular distance, so the representation is invariant to the
                    subject's distance from/position in the camera frame (required for
                    it to mean anything across different users/sessions/cameras).
      ear           float32 -- mean eye-aspect-ratio across both eyes (blink proxy)
      mar           float32 -- mouth-aspect-ratio (mouth-opening proxy)
      yaw, pitch, roll float32 -- head pose in degrees
    """
    rgb = image_bgr[:, :, ::-1].copy()
    mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = _get_landmarker().detect(mp_img)
    if not result.face_blendshapes or not result.face_landmarks:
        return None

    scores = np.array([c.score for c in result.face_blendshapes[0]], dtype=np.float32)

    h, w = image_bgr.shape[:2]
    lm = result.face_landmarks[0]
    pts_norm = np.array([(p.x, p.y, p.z) for p in lm], dtype=np.float64)  # normalised [0,1] xy, relative z
    pts_px = pts_norm[:, :2] * np.array([w, h])

    nose = pts_norm[1].copy()
    inter_ocular = np.linalg.norm(pts_norm[33][:2] - pts_norm[263][:2])
    scale = inter_ocular if inter_ocular > 1e-6 else 1.0
    landmarks_norm = ((pts_norm - nose) / scale).astype(np.float32)

    left_pts = pts_norm[_LEFT_EYE][:, :2]
    right_pts = pts_norm[_RIGHT_EYE][:, :2]
    ear = float(np.mean([_ear(left_pts), _ear(right_pts)]))

    mh = np.linalg.norm(pts_norm[_MOUTH_H[0]][:2] - pts_norm[_MOUTH_H[1]][:2])
    mv = np.linalg.norm(pts_norm[_MOUTH_V[0]][:2] - pts_norm[_MOUTH_V[1]][:2])
    mar = float(mv / mh) if mh > 1e-9 else 0.0

    yaw, pitch, roll = _head_pose(pts_px, w, h)

    return {
        "blendshapes": scores,
        "landmarks_norm": landmarks_norm,
        "ear": np.float32(ear),
        "mar": np.float32(mar),
        "yaw": np.float32(yaw),
        "pitch": np.float32(pitch),
        "roll": np.float32(roll),
    }
