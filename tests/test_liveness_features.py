"""The liveness recorder: correct numbers, and nothing but numbers on disk."""
import csv

import numpy as np
import pytest

from neuralvote.liveness_features import FEATURES, META, frame_features, write_clip
from neuralvote.vision import Face
from record_liveness import N_FRAMES, clip_problem


def make_face(scale=1.0):
    box = np.array([100, 50, 100, 200], np.float32) * scale
    lm = np.array([[130, 110], [170, 110], [150, 150], [135, 190], [165, 190]], np.float32) * scale
    return Face(box, lm, 0.9, np.zeros(15, np.float32))


def test_features_are_correct_and_resolution_independent():
    a = frame_features(make_face(), 640, 480)
    b = frame_features(make_face(2.0), 1280, 960)
    assert list(a) == FEATURES
    assert a["yaw"] == pytest.approx(0) and a["nose_mouth_ratio"] == pytest.approx(1.0)
    assert a["nose_x"] == pytest.approx(0.5) and a["nose_y"] == pytest.approx(0.5)
    assert a == pytest.approx(b)


def test_clip_csv_holds_only_numbers_and_never_overwrites(tmp_path):
    meta = {"session": "s1", "person": "p", "label": "real", "kind": "face", "clip": 1}
    rows = [{"t": 0.0, "face_found": 1, **frame_features(make_face(), 640, 480)}, {"t": 0.07, "face_found": 0}]
    path = tmp_path / "live" / "c.csv"
    write_clip(path, meta, rows)
    got = list(csv.DictReader(path.read_text().splitlines()))
    assert list(got[0]) == META + FEATURES and len(got) == 2
    assert all(np.isfinite(float(got[0][f])) for f in FEATURES)
    assert got[1]["yaw"] == "" and got[1]["face_found"] == "0"
    with pytest.raises(FileExistsError):
        write_clip(path, meta, rows)


def test_bad_clips_are_refused():
    assert clip_problem([{"face_found": 1}] * N_FRAMES) is None
    assert "too slow" in clip_problem([{"face_found": 1}] * 10)
    assert "face seen" in clip_problem([{"face_found": 0}] * N_FRAMES)
