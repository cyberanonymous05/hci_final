import numpy as np
from eager.faithfulness import comprehensiveness, sufficiency, deletion_auc

# toy predict_fn: prob = normalized sum of "face" window only -> face is the ONLY driver
def make_predict():
    def predict(windows):
        signal = float(np.abs(windows["face"]).sum())
        other = float(np.abs(windows["gaze"]).sum())
        total = signal + other + 1e-9
        return 0, signal / total       # pred idx 0, prob = face share
    return predict

def test_comprehensiveness_positive_when_top_modality_matters():
    predict = make_predict()
    windows = {"face": np.ones((4, 3)), "gaze": np.ones((4, 2)) * 0.01}
    attribution = {"face": 0.9, "gaze": 0.1}
    c = comprehensiveness(predict, windows, attribution, top_k=1)
    assert c > 0.5     # removing face collapses the prob

def test_sufficiency_high_with_top_modality():
    predict = make_predict()
    windows = {"face": np.ones((4, 3)), "gaze": np.ones((4, 2)) * 0.01}
    attribution = {"face": 0.9, "gaze": 0.1}
    s = sufficiency(predict, windows, attribution, top_k=1)
    assert s > 0.5

def test_deletion_auc_in_range():
    predict = make_predict()
    windows = {"face": np.ones((4, 3)), "gaze": np.ones((4, 2))}
    attribution = {"face": 0.9, "gaze": 0.1}
    auc = deletion_auc(predict, windows, attribution)
    assert 0.0 <= auc <= 1.0
