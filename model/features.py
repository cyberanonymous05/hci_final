import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

BLENDSHAPE_DIM = 52
_landmarker = None

def _get_landmarker():
    global _landmarker
    if _landmarker is None:
        base = python.BaseOptions(model_asset_path="model/face_landmarker.task")
        opts = vision.FaceLandmarkerOptions(
            base_options=base, output_face_blendshapes=True, num_faces=1)
        _landmarker = vision.FaceLandmarker.create_from_options(opts)
    return _landmarker

def extract_blendshapes(image_bgr):
    rgb = image_bgr[:, :, ::-1].copy()
    mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = _get_landmarker().detect(mp_img)
    if not result.face_blendshapes:
        return None
    scores = [c.score for c in result.face_blendshapes[0]]
    return np.array(scores, dtype=np.float32)
