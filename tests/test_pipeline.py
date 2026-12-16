"""Basic checks that need no face photos: run with  python -m pytest tests"""
import threading

import cv2
import numpy as np
import pytest

from neuralvote.evaluate import wilson
from neuralvote.pipeline import NEW, REPEAT, REVIEW, NeuralVote, load_config, open_store
from neuralvote.store import Store
from neuralvote.vision import FaceEngine, decode_image


def make_system(tmp_path):
    return NeuralVote(load_config(), store=Store(tmp_path / "t.db"))


def unit(v):
    return (v / np.linalg.norm(v)).astype(np.float32)


def test_three_way_decision(tmp_path):
    nv = make_system(tmp_path)
    rng = np.random.default_rng(0)
    a = unit(rng.normal(size=128))
    nv.store.enroll(a, "B1")
    t_new, t_rep = nv.cfg["matcher"]["new_threshold"], nv.cfg["matcher"]["repeat_threshold"]
    # build probes with an exact cosine similarity to the enrolled template
    noise = rng.normal(size=128); noise -= noise @ a * a; noise = unit(noise)
    probe = lambda s: unit(s * a + np.sqrt(1 - s * s) * noise)
    assert nv.match(probe(t_rep + 0.05))[0] == REPEAT
    assert nv.match(probe((t_new + t_rep) / 2))[0] == REVIEW
    assert nv.match(probe(t_new - 0.05))[0] == NEW


def test_blank_image_has_no_face(tmp_path):
    nv = make_system(tmp_path)
    assert nv.check(np.full((480, 640, 3), 127, np.uint8)).decision == "NO_FACE"


def test_wipe_removes_everything(tmp_path):
    nv = make_system(tmp_path)
    nv.store.enroll(unit(np.ones(128)), "B1")
    nv.store.wipe()
    assert nv.store.counts()["voters"] == 0


def test_wilson_interval_zero_events():
    lo, hi = wilson(0, 100)
    assert lo == 0 and 0.03 < hi < 0.04


# ---------- visitors are kept apart ----------
def test_two_sessions_share_the_models_but_not_voters_or_settings():
    cfg = load_config()
    engine = FaceEngine(cfg)
    a, b = NeuralVote(cfg, engine), NeuralVote(cfg, engine)
    emb = unit(np.ones(128))
    a.store.enroll(emb, "B1")
    a.store.add_review(a.store.log("B1", REVIEW, 0.4, "x", {}), 0.4, "x", emb)
    a.cfg["matcher"]["repeat_threshold"] = 0.99
    a.cfg["quality"]["min_sharpness"] = 0
    assert a.engine is b.engine
    assert a.match(emb)[0] == REPEAT and b.match(emb)[0] == NEW
    assert b.store.counts() == {"voters": 0, "pending_reviews": 0} and b.store.events() == []
    assert b.cfg == cfg == load_config()


def test_session_mode_writes_no_database_file(tmp_path, monkeypatch):
    """Looks at what SQLite itself opens, and at the configured folder."""
    monkeypatch.chdir(tmp_path)
    cfg = load_config()
    assert cfg["storage"]["mode"] == "session"                    # the default must be the safe one
    cfg["storage"]["database"] = str(tmp_path / "data" / "x.db")
    store = open_store(cfg)
    store.enroll(unit(np.ones(128)), "B1")
    store.wipe()
    assert [row[2] for row in store.db.execute("PRAGMA database_list")] == [""]       # "" = no file behind it
    assert list(tmp_path.iterdir()) == []


def test_file_mode_keeps_voters_after_a_restart(tmp_path):
    cfg = load_config()
    cfg["storage"].update(mode="file", database=str(tmp_path / "data" / "x.db"))
    open_store(cfg).enroll(unit(np.ones(128)), "B1")
    assert open_store(cfg).counts()["voters"] == 1


def test_unknown_storage_mode_is_refused():
    cfg = load_config()
    cfg["storage"]["mode"] = "flie"
    with pytest.raises(ValueError, match="storage.mode"):
        open_store(cfg)


def test_detector_is_never_used_by_two_sessions_at_once():
    """Two threads with different picture sizes: size and detection must always belong together."""
    engine, errors, size = FaceEngine(load_config()), [], {}

    class Detector:
        busy = False
        def setInputSize(self, s):
            if self.busy:
                errors.append("setInputSize during another detection")
            self.busy = True; size["now"] = s
        def detect(self, img):
            threading.Event().wait(0.001)
            if size["now"] != (img.shape[1], img.shape[0]):
                errors.append("wrong size")
            self.busy = False
            return 0, None
    engine.detector = Detector()
    work = lambda w: [engine.detect(np.zeros((50, w, 3), np.uint8)) for _ in range(30)]
    threads = [threading.Thread(target=work, args=(w,)) for w in (60, 90, 120)]
    [t.start() for t in threads]; [t.join() for t in threads]
    assert errors == []


def test_decode_image_refuses_junk_and_huge_pictures():
    ok = cv2.imencode(".png", np.zeros((20, 30, 3), np.uint8))[1].tobytes()
    huge = cv2.imencode(".png", np.zeros((8000, 8000), np.uint8))[1].tobytes()        # 64 megapixels
    assert decode_image(ok).shape == (20, 30, 3)
    assert decode_image(b"junk") is None and decode_image(b"") is None and decode_image(huge) is None
