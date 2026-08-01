from model.mapper import map_valence_arousal, map_emotion

def test_va_boredom():
    assert map_valence_arousal(0.0, 0.1) == "boredom"

def test_va_frustration():
    assert map_valence_arousal(-0.5, 0.8) == "frustration"

def test_va_focus():
    assert map_valence_arousal(0.4, 0.8) == "focus"

def test_emotion_map():
    assert map_emotion("angry") == "frustration"
    assert map_emotion("neutral") == "focus"
    assert map_emotion("sad") == "boredom"
