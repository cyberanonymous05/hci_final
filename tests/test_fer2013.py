import numpy as np
from data.fer2013 import load_fer2013, EMOTIONS

def test_load_fer2013(tmp_path):
    csv = tmp_path / "fer2013.csv"
    px = " ".join(["0"] * 2304)
    csv.write_text(f"emotion,pixels,Usage\n3,{px},Training\n4,{px},PublicTest\n")
    images, labels, usage = load_fer2013(str(csv))
    assert images.shape == (2, 48, 48)
    assert list(labels) == [3, 4]
    assert list(usage) == ["Training", "PublicTest"]
    assert len(EMOTIONS) == 7
