"""Opens every page of the real app in simulated browser sessions."""
import io
import tempfile
import tomllib
import zipfile
from pathlib import Path

import numpy as np
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

import neuralvote.pipeline as pipeline
from neuralvote.pipeline import NEW, REPEAT, REVIEW, GateResult
from neuralvote.uploads import MAX_ZIP_MB

PAGES = ["overview", "gate_check", "officer_review", "dashboard", "evaluation", "how_it_works"]
EMB = np.full(128, 1 / np.sqrt(128), np.float32)


def new_session() -> AppTest:
    return AppTest.from_file(str(pipeline.ROOT / "app.py"), default_timeout=60).run()


def open_page(app, name):
    app.switch_page(f"views/{name}.py").run()
    assert not app.exception, name
    return app


def text(app) -> str:
    return "\n".join(e.value for e in [*app.title, *app.header, *app.markdown, *app.caption])


def button(app, label):
    return next(b for b in app.button if b.label == label)


@pytest.fixture
def config(tmp_path, monkeypatch):
    """A config whose database path is temporary, so no test can touch real data."""
    cfg = pipeline.load_config()
    cfg["storage"]["database"] = str(tmp_path / "data" / "test.db")
    monkeypatch.setattr(pipeline, "load_config", lambda: cfg)
    st.cache_resource.clear()
    yield cfg
    st.cache_resource.clear()


@pytest.fixture
def app(config):
    return new_session()


def test_every_page_opens_with_privacy_note_and_footer(app):
    for page in PAGES:
        open_page(app, page)
        assert "never saved" in text(app) and "Built by Ashray Poudel" in text(app), page


def test_pages_with_data(app):
    nv = app.session_state.nv
    vid = nv.store.enroll(EMB, "Booth-1")
    for decision, score in ((NEW, None), (REVIEW, 0.4), (REPEAT, 0.9), ("NO_FACE", None)):
        ev = nv.store.log("Booth-1", decision, score, vid if score else None, {"timings_ms": {"total": 40.0}})
    nv.store.add_review(ev, 0.4, vid, EMB)
    open_page(app, "dashboard")
    assert {m.label: m.value for m in app.main.metric}["Already voted"] == "1"
    open_page(app, "officer_review")
    button(app, "Different person: allow").click().run()
    assert not app.exception and nv.store.counts()["voters"] == 2 and nv.store.pending_reviews() == []


@pytest.mark.parametrize("decision, title", [(NEW, "Allow"), (REVIEW, "Officer check"), (REPEAT, "Already voted"),
                                             ("REJECTED_LIVENESS", "Liveness check failed")])
def test_result_card(app, decision, title):
    vid = app.session_state.nv.store.enroll(EMB, "Booth-1")
    app.session_state.gate_res = GateResult(decision, "why", 0.4, vid)
    open_page(app, "gate_check")
    assert title in app.main.header[0].value


def test_two_browser_sessions_share_nothing(config, tmp_path):
    a, b = new_session(), new_session()
    a.session_state.nv.store.enroll(EMB, "Booth-1")
    a.session_state.nv.store.log("Booth-1", NEW, None, None, {})
    next(s for s in a.slider if s.label == "Allow below").set_value(0.10).run()
    b.run()
    assert a.session_state.nv.engine is b.session_state.nv.engine
    assert a.session_state.nv.store.counts()["voters"] == 1
    assert b.session_state.nv.store.counts() == {"voters": 0, "pending_reviews": 0}
    assert b.session_state.nv.cfg["matcher"]["new_threshold"] == config["matcher"]["new_threshold"] == 0.28
    assert not (tmp_path / "data").exists()                     # session mode: no database file


def test_file_mode_shares_one_database(config, tmp_path):
    config["storage"]["mode"] = "file"
    a, b = new_session(), new_session()
    a.session_state.nv.store.enroll(EMB, "Booth-1")
    assert b.session_state.nv.store.counts()["voters"] == 1
    assert (tmp_path / "data" / "test.db").exists() and "file on this computer" in text(a)


def test_clear_my_session_data(app):
    app.session_state.nv.store.enroll(EMB, "Booth-1")
    app.session_state["gate_res"] = GateResult(NEW, "x")
    button(app, "Clear my session data").click().run()
    assert app.session_state.nv.store.counts()["voters"] == 0 and "gate_res" not in app.session_state


def test_unpacked_zip_photos_are_deleted(app, tmp_path, monkeypatch):
    unpack = tmp_path / "unpack"; unpack.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(unpack))
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("a_1.jpg", b"not a real photo")
    open_page(app, "evaluation")
    assert button(app, "Run evaluation").disabled and not [t for t in app.main.text_input]      # no server folder input
    app.file_uploader[0].set_value(("photos.zip", buf.getvalue(), "application/zip")).run()
    button(app, "Run evaluation").click().run()
    assert "two usable face images" in text(app)
    assert list(Path(unpack).iterdir()) == []


def test_upload_limit_is_the_same_in_both_places():
    toml = tomllib.loads((pipeline.ROOT / ".streamlit" / "config.toml").read_text())
    assert toml["server"]["maxUploadSize"] == MAX_ZIP_MB == 50


@pytest.mark.parametrize("label, section, name, values", [
    ("Allow below", "matcher", "new_threshold", [0.20, 0.25, 0.30]),
    ("Already voted at", "matcher", "repeat_threshold", [0.50, 0.55, 0.60]),
    ("Head-turn check", "liveness", "enabled", [False, True, False]),
    ("Head turn needed", "liveness", "min_turn_yaw", [0.35, 0.30, 0.25]),
    ("Most turn", "liveness", "max_front_yaw", [0.30, 0.35, 0.40]),
    ("Lowest sharpness", "quality", "min_sharpness", [60.0, 40.0, 20.0]),
    ("Smallest face", "quality", "min_face_px", [60, 70, 90]),
    ("Use the quality network", "quality", "use_learned", [True, False, True]),
])
def test_every_change_to_a_setting_counts(app, label, section, name, values):
    """Regression: every second change used to be ignored, because the widget default moved with the setting."""
    for value in values:
        [w for w in [*app.slider, *app.toggle] if w.label.startswith(label)][0].set_value(value).run()
        assert app.session_state.nv.cfg[section][name] == pytest.approx(value)
        open_page(app, "dashboard")                             # settings must survive a page change
        assert app.session_state.nv.cfg[section][name] == pytest.approx(value)


def test_repeat_threshold_never_drops_below_new_threshold(app):
    [w for w in app.slider if w.label == "Allow below"][0].set_value(0.60).run()
    assert app.session_state.nv.cfg["matcher"]["repeat_threshold"] == pytest.approx(0.60)
