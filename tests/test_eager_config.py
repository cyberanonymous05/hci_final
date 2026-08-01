from model.config import load_config

def test_eager_block():
    e = load_config()["eager"]
    assert e["states"] == ["engaged", "bored", "confused", "frustrated"]
    assert e["modalities"] == ["face", "gaze", "blink", "headpose", "typing", "mouse", "scroll"]
    assert set(e["modalities"]) == set(e["feat_dims"].keys())
    assert e["d_model"] >= 8
    assert 0.0 < e["tau"] < 1.0
