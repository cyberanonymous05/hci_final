import numpy as np
from eager.daisee import parse_labels, synth_face_dataset, DAISEE_STATES

def test_parse_labels(tmp_path):
    csv = tmp_path / "labels.csv"
    # header: ClipID,Boredom,Engagement,Confusion,Frustration
    csv.write_text("ClipID,Boredom,Engagement,Confusion,Frustration\n"
                   "c1,0,3,1,0\nc2,2,0,0,1\n")
    rows = parse_labels(str(csv))
    assert rows[0] == ("c1", DAISEE_STATES.index("engaged"))
    assert rows[1] == ("c2", DAISEE_STATES.index("bored"))

def test_synth_face_dataset_shape_and_determinism():
    X1, y1 = synth_face_dataset(n_per_state=5, T=16, seed=42)
    X2, y2 = synth_face_dataset(n_per_state=5, T=16, seed=42)
    assert X1.shape == (20, 16, 52)
    assert y1.shape == (20,)
    assert set(y1.tolist()) == {0, 1, 2, 3}
    assert np.allclose(X1, X2)
