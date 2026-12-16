"""take_photos.py with a simulated camera: saves only suitable photos, never overwrites, undo works."""
import numpy as np

import take_photos as T
from neuralvote.vision import Face, Quality


class FakeEngine:
    problems: list = []
    n_faces = 1

    def __init__(self, cfg): pass
    def detect(self, img):
        f = Face(np.array([200, 100, 200, 200], np.float32), np.zeros((5, 2), np.float32), 0.9, np.zeros(15))
        return img, [f] * self.n_faces
    def align(self, img, face): return img
    def quality(self, face, aligned, thresholds): return Quality(not self.problems, 200, 150, 120, 0.0, list(self.problems))


class FakeCamera:
    def __init__(self, *_): pass
    def isOpened(self): return True
    def read(self): return True, np.full((480, 640, 3), 127, np.uint8)
    def release(self): pass


def run(monkeypatch, folder, keys, problems=(), n_faces=1):
    keys = iter(keys)
    monkeypatch.setattr(FakeEngine, "problems", list(problems))
    monkeypatch.setattr(FakeEngine, "n_faces", n_faces)
    monkeypatch.setattr(T, "FaceEngine", FakeEngine)
    monkeypatch.setattr(T, "OUT", folder)
    monkeypatch.setattr(T.cv2, "VideoCapture", FakeCamera)
    monkeypatch.setattr(T.cv2, "waitKey", lambda _: ord(next(keys)))
    for name in ("imshow", "namedWindow", "destroyAllWindows"):
        monkeypatch.setattr(T.cv2, name, lambda *a: None)
    monkeypatch.setattr("sys.argv", ["take_photos.py", "--person", "Ashray"])
    T.main()
    return sorted(p.name for p in folder.iterdir())


def test_saves_numbers_and_undo(monkeypatch, tmp_path):
    (tmp_path / "ashray_1.png").write_bytes(b"old photo")
    assert run(monkeypatch, tmp_path, "  uq") == ["ashray_1.png", "ashray_2.jpg"]
    assert (tmp_path / "ashray_1.png").read_bytes() == b"old photo"


def test_unsuitable_photos_are_not_saved(monkeypatch, tmp_path):
    assert run(monkeypatch, tmp_path, " q", problems=["image blurry"]) == []
    assert run(monkeypatch, tmp_path, " q", n_faces=2) == []
    assert run(monkeypatch, tmp_path, " q", n_faces=0) == []
