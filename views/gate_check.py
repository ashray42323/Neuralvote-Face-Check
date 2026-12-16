import hashlib

import cv2
import plotly.graph_objects as go
import streamlit as st

from neuralvote.pipeline import NEW, REPEAT, REVIEW
from neuralvote.vision import decode_image
from views import common
from views.common import COLORS, FINAL, ICONS, TITLES

ss = st.session_state
nv = common.visitor()
cfg, m = nv.cfg, nv.cfg["matcher"]


def hint(ok: bool, text: str) -> None:
    st.markdown(f"{':material/check:' if ok else ':material/refresh:'} {text}")


def photo_hints(img, kind: str) -> None:
    """Instant feedback under each photo, so the voter can retake it before the check runs."""
    img, faces = nv.engine.detect(img)
    if not faces:
        hint(False, "No face found. Please retake this photo.")
        return
    turn, live = faces[0].yaw, cfg["liveness"]
    if kind == "turn":
        ok = abs(turn) >= live["min_turn_yaw"]
        hint(ok, f"Head turn is fine ({abs(turn):.2f})." if ok else
             f"Turn your head more: {abs(turn):.2f}, needs at least {live['min_turn_yaw']:.2f}.")
        return
    ok = abs(turn) <= live["max_front_yaw"]
    hint(ok, f"Looking straight at the camera ({abs(turn):.2f})." if ok else
         f"Look straight at the camera: head turn {abs(turn):.2f}, at most {live['max_front_yaw']:.2f}.")
    q = nv.engine.quality(faces[0], nv.engine.align(img, faces[0]), cfg["quality"], check_pose=False)
    hint(q.passed, "Photo quality is fine." if q.passed else "; ".join(q.reasons).capitalize() + ".")
    if q.learned_score is not None:
        st.caption(f"Quality network score {q.learned_score:.2f}, needs {cfg['quality']['learned_min_score']:.2f}.")


def similarity_bar(score: float) -> None:
    low, high = m["new_threshold"], m["repeat_threshold"]
    fig = go.Figure()
    for x0, x1, d, text in ((-0.2, low, NEW, "Allow"), (low, high, REVIEW, "Officer"), (high, 1.0, REPEAT, "Already voted")):
        if x1 > x0:
            fig.add_vrect(x0=x0, x1=x1, fillcolor=COLORS[d], opacity=0.25, line_width=0)
            fig.add_annotation(x=(x0 + x1) / 2, y=1.0, yref="paper", yanchor="bottom", text=text, showarrow=False,
                               font=dict(size=11, color="#222222"))
    fig.add_vline(x=min(max(score, -0.2), 1.0), line_width=4, line_color="#222222")
    fig.update_layout(height=120, margin=dict(l=8, r=8, t=24, b=40), plot_bgcolor="white", showlegend=False,
                      xaxis=dict(range=[-0.2, 1], title="Similarity to the closest enrolled voter", fixedrange=True),
                      yaxis=dict(visible=False, fixedrange=True))
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
    st.caption(f"Similarity {score:.2f}. Below {low:.2f}: allow. {high:.2f} or higher: already voted. In between: officer check.")


def explain(res) -> str:
    if res.decision == NEW:
        return ("First voter, so there is nobody to compare with yet. The face code is now enrolled." if res.score is None
                else "Not similar to anyone who has voted. The face code is now enrolled.")
    if res.decision in (REPEAT, REVIEW):
        info = nv.store.voter_info(res.matched_id)
        who = f"voter `{res.matched_id}`" + (f", who checked in at {common.clock(info['created_at'])}" if info else "")
        return f"This face matches {who}." if res.decision == REPEAT else \
            f"This face is close to {who}, but not close enough to be sure. The case is now under Officer review."
    return res.message


def show_result(res) -> None:
    with st.container(border=True, key=f"result_{res.decision if res.decision in FINAL else 'other'}"):
        st.header(f"{ICONS.get(res.decision, ':material/refresh:')} {TITLES[res.decision]}", anchor=False)
        st.write(explain(res))
        if res.score is not None:
            similarity_bar(res.score)
        with st.expander("Technical details"):
            if res.annotated is not None:
                st.image(cv2.cvtColor(res.annotated, cv2.COLOR_BGR2RGB), caption="What the system saw (not saved)", width=420)
            if res.quality:
                st.write("Quality checks", res.quality)
            if res.liveness:
                st.write("Liveness", res.liveness)
            if res.top_scores:
                st.write("Closest voters", [{"voter": v, "similarity": round(s, 3)} for v, s in res.top_scores])
            st.write("Processing time (ms)", {k: round(v, 1) for k, v in res.timings_ms.items()})


n = ss.voter_n
st.title("Gate check", anchor=False)
st.write(f"Voter {n + 1}. Take the photos below. The check runs by itself.")
src = st.segmented_control("Photo source", ["Webcam", "Upload"], default="Webcam", required=True, key="src")
live_on = cfg["liveness"]["enabled"]


def grab(label: str, key: str):
    """Returns (file, picture). Both are None until there is a usable photo."""
    if src == "Webcam":
        f = st.camera_input(label, key=f"{key}_cam_{n}", label_visibility="collapsed")
    else:
        f = st.file_uploader(label, ["jpg", "jpeg", "png"], key=f"{key}_up_{n}", label_visibility="collapsed")
    if f is None:
        return None, None
    img = decode_image(f.getvalue())
    if img is None:
        hint(False, "This file could not be read as a photo, or it is larger than 50 megapixels.")
        return None, None
    photo_hints(img, key)
    return f, img


shot2 = img2 = None
left, right = st.columns(2)
with left.container(border=True, height="stretch"):
    st.markdown("**Step 1: look straight at the camera**")
    shot1, img1 = grab("Front photo", "front")
with right.container(border=True, height="stretch"):
    st.markdown("**Step 2: turn your head to one side**")
    if not live_on:
        st.caption("The head-turn check is off. One front photo is enough.")
    elif img1 is None:                       # phones cannot run two camera previews at once
        st.caption("This step opens after the front photo.")
    else:
        shot2, img2 = grab("Head-turn photo", "turn")

ready = img1 is not None and (not live_on or img2 is not None)
res = ss.get("gate_res")
if ready and not (res is not None and res.decision in FINAL):
    sig = hashlib.sha256(shot1.getvalue() + (shot2.getvalue() if shot2 is not None else b"")).hexdigest()
    if ss.get("gate_sig") != sig:            # run once per new set of photos
        with st.spinner("Checking the face..."):
            res = ss.gate_res = nv.check(img1, booth=ss.booth, turn_img=img2 if live_on else None)
        ss.gate_sig = sig

if res is not None:
    show_result(res)
    if res.decision in FINAL:
        st.button("Next voter", type="primary", icon=":material/arrow_forward:", on_click=common.next_voter)
    else:
        st.caption("Retake the photo above. The check runs again by itself.")
