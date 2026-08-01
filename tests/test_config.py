from model.config import load_config

def test_load_config_has_required_keys():
    cfg = load_config()
    assert cfg["seed"] == 42
    assert cfg["window"] >= 1
    assert set(cfg["states"]) == {"boredom", "frustration", "focus", "unknown"}
    assert "fer2013_dir" in cfg["paths"]
