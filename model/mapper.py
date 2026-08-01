def map_valence_arousal(valence: float, arousal: float) -> str:
    if arousal < 0.33:
        return "boredom"
    if valence < 0 and arousal >= 0.33:
        return "frustration"
    return "focus"

_EMOTION = {
    "angry": "frustration", "disgust": "frustration", "fear": "frustration",
    "neutral": "focus", "happy": "focus", "surprise": "focus", "sad": "boredom",
}

def map_emotion(emotion: str) -> str:
    return _EMOTION.get(emotion, "focus")
