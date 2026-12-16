"""Parts shared by every page: the visitor's own pipeline, settings, styles, privacy note and footer."""
from __future__ import annotations

import datetime as dt
import json
from zoneinfo import ZoneInfo

import streamlit as st

from neuralvote import pipeline
from neuralvote.pipeline import NEW, REPEAT, REVIEW, ROOT, NeuralVote, open_store
from neuralvote.vision import FaceEngine

GREY = "#444444"
COLORS = {NEW: "#2E7D32", REVIEW: "#E08A00", REPEAT: "#C62828"}        # the only strong colours in the app
TITLES = {NEW: "Allow", REVIEW: "Officer check", REPEAT: "Already voted", "REJECTED_QUALITY": "Retake the photo",
          "REJECTED_LIVENESS": "Liveness check failed", "NO_FACE": "No face found",
          "MULTIPLE_FACES": "One person at a time"}
ICONS = {NEW: ":material/check_circle:", REVIEW: ":material/badge:", REPEAT: ":material/block:"}
FINAL = {NEW, REPEAT, REVIEW}          # decisions that close a voter's turn


# ---------------- one pipeline per visitor, one set of models for everybody ----------------
@st.cache_resource(show_spinner="Loading the face models...")
def shared_engine() -> FaceEngine:
    return FaceEngine(pipeline.load_config())


@st.cache_resource(show_spinner=False)
def shared_file_store():
    """Only for storage.mode "file": all browser tabs must see the same voters."""
    return open_store(pipeline.load_config())


def visitor() -> NeuralVote:
    ss = st.session_state
    if "nv" not in ss:
        cfg = pipeline.load_config()
        store = shared_file_store() if cfg["storage"]["mode"] == "file" else open_store(cfg)
        ss.nv = NeuralVote(cfg, shared_engine(), store)         # NeuralVote keeps its own deep copy of cfg
        ss.voter_n = 0
        ss.zip_n = 0
    return ss.nv


def is_file_mode(nv: NeuralVote) -> bool:
    return nv.cfg["storage"]["mode"] == "file"


def next_voter() -> None:
    st.session_state.voter_n += 1       # new widget keys, so the old photos are dropped
    for k in ("gate_sig", "gate_res"):
        st.session_state.pop(k, None)


# ---------------- sidebar ----------------
def _key(cfg: dict, section: str, name: str) -> str:
    """Widget key for one setting, filled from cfg the first time. Passing the changing cfg value as the widget's
    default instead would make Streamlit build a new widget after each change and ignore the next one."""
    key = f"{section}.{name}"
    st.session_state.setdefault(key, cfg[section][name])
    return key


def settings(nv: NeuralVote) -> None:
    """Sidebar settings. They change only this visitor's copy of the config."""
    cfg = nv.cfg
    m, live, q = cfg["matcher"], cfg["liveness"], cfg["quality"]
    st.sidebar.header("Settings")
    with st.sidebar.expander("Booth"):
        st.session_state.setdefault("booth", "Booth-1")
        st.text_input("Booth name", key="booth", max_chars=40)
    with st.sidebar.expander("Decision thresholds"):
        st.caption("Similarity to the closest enrolled voter. Scores between the two values go to the officer.")
        m["new_threshold"] = st.slider("Allow below", 0.0, 1.0, step=0.01, key=_key(cfg, "matcher", "new_threshold"))
        key = _key(cfg, "matcher", "repeat_threshold")
        st.session_state[key] = max(st.session_state[key], m["new_threshold"])
        m["repeat_threshold"] = st.slider("Already voted at or above", 0.0, 1.0, step=0.01, key=key)
    with st.sidebar.expander("Liveness"):
        live["enabled"] = st.toggle("Head-turn check", key=_key(cfg, "liveness", "enabled"))
        live["min_turn_yaw"] = st.slider("Head turn needed", 0.15, 0.9, step=0.05, key=_key(cfg, "liveness", "min_turn_yaw"))
        live["max_front_yaw"] = st.slider("Most turn allowed in the front photo", 0.05, 0.5, step=0.05,
                                          key=_key(cfg, "liveness", "max_front_yaw"))
    with st.sidebar.expander("Camera tuning"):
        st.caption("Change these if your webcam or lighting causes too many retakes.")
        q["min_sharpness"] = st.slider("Lowest sharpness", 0.0, 300.0, step=5.0, key=_key(cfg, "quality", "min_sharpness"))
        q["min_face_px"] = st.slider("Smallest face (pixels)", 30, 200, step=5, key=_key(cfg, "quality", "min_face_px"))
        if nv.engine.quality_net is not None:
            q["use_learned"] = st.toggle("Use the quality network", key=_key(cfg, "quality", "use_learned"),
                                         help="Replaces the sharpness and brightness rules. See How it works.")
            if q["use_learned"]:
                q["learned_min_score"] = st.slider("Lowest quality score", 0.0, 1.0, step=0.05,
                                                   key=_key(cfg, "quality", "learned_min_score"))


def show_counts(nv: NeuralVote, slot) -> None:
    c = nv.store.counts()
    with slot.container():
        a, b = st.columns(2)
        a.metric("Voters", c["voters"])
        b.metric("Waiting for officer", c["pending_reviews"])


def _clear(nv: NeuralVote) -> None:
    nv.store.wipe()
    next_voter()
    st.session_state.zip_n += 1
    st.session_state.pop("eval", None)
    st.toast("All face codes, decisions, reviews and results were deleted.", icon=":material/delete:")


def clear_button(nv: NeuralVote) -> None:
    label = "Clear all stored data" if is_file_mode(nv) else "Clear my session data"
    st.sidebar.button(label, icon=":material/delete:", on_click=_clear, args=(nv,), width="stretch")


# ---------------- page furniture ----------------
def style() -> None:
    cards = "".join(f".st-key-result_{d}{{border-left:8px solid {c};}}"
                    f".st-key-result_{d} h2 span[role='img']{{color:{c};}}" for d, c in COLORS.items())
    st.html(f"""<style>
        [data-testid='stMainBlockContainer'] {{max-width: 1100px;}}
        {cards}
        .st-key-result_other {{border-left: 8px solid {GREY};}}
        .st-key-diagram_narrow {{display: none;}}
        @media (max-width: 640px) {{
            .st-key-diagram_wide {{display: none;}}
            .st-key-diagram_narrow {{display: flex;}}
            [data-testid='stMainBlockContainer'] {{padding-left: 1rem; padding-right: 1rem;}}
        }}
    </style>""")


def note(text: str, icon: str = ":material/info:") -> None:
    """Neutral message box. The coloured Streamlit boxes are avoided: strong colours are kept for the decisions."""
    with st.container(border=True):
        st.markdown(f"{icon} {text}")


def privacy_note(nv: NeuralVote) -> None:
    if is_file_mode(nv):
        text = ("Photos are processed in memory and never saved. Face codes and decisions are stored in a file on this "
                "computer until you clear them.")
    else:
        text = ("Photos are processed in memory and never saved. Face codes exist only for your session and are cleared "
                "when you close the tab.")
    st.caption(f":material/lock: {text}")


def diagram() -> None:
    """A wide version for computers and a tall one for phones; the style sheet shows one of them."""
    for size in ("wide", "narrow"):
        with st.container(key=f"diagram_{size}"):
            name = "pipeline.svg" if size == "wide" else "pipeline_narrow.svg"
            st.image(str(ROOT / "assets" / name), width="stretch" if size == "narrow" else 780)


def footer(nv: NeuralVote) -> None:
    about = nv.cfg["about"]
    parts = [f"Built by {about['author']}"]
    for key, label in (("github", "GitHub"), ("linkedin", "LinkedIn"), ("live_demo", "Live demo")):
        url = str(about.get(key) or "")
        if url.startswith("https://"):
            parts.append(f"[{label}]({url})")
        elif key != "live_demo":
            parts.append(label)                 # placeholder still in config.yaml: plain text, no broken link
    st.divider()
    st.caption(" · ".join(parts))


# ---------------- helpers ----------------
def clock(ts: float) -> str:
    """Time of day in the visitor's own time zone (the live server runs on UTC)."""
    try:
        zone = ZoneInfo(st.context.timezone)
    except Exception:                           # unknown time zone: use the computer's own
        zone = None
    return dt.datetime.fromtimestamp(ts, zone).strftime("%H:%M:%S")


def read_report(name: str) -> dict | None:
    path = ROOT / "models" / name
    return json.loads(path.read_text()) if path.exists() else None
