import numpy as np
import torch
from eager.synth import gen_behavior

def make_sample(face_window, state, T, rng):
    face = face_window.astype(np.float32)
    # documented proxies from blendshape channels (indices chosen as fixed subsets)
    gaze = face[:, [11, 12]]                       # eyeLook-ish channels
    blink = face[:, [9]]                           # eyeBlink-ish channel
    headpose = face[:, [0, 1, 2]]                  # first 3 channels as pose proxy
    behav = gen_behavior(state, T, rng)
    return {"face": face, "gaze": gaze, "blink": blink, "headpose": headpose,
            "typing": behav["typing"], "mouse": behav["mouse"], "scroll": behav["scroll"]}

def windows_to_tensors(sample):
    return {k: torch.from_numpy(v.astype(np.float32)).unsqueeze(0) for k, v in sample.items()}
