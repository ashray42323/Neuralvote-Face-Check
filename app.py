"""NeuralVote: a face check at the polling gate that stops double voting.

Run:  streamlit run app.py      (or run_mac_linux.sh / run_windows.bat)
"""
import streamlit as st

from views import common

st.set_page_config(page_title="NeuralVote", page_icon=":material/how_to_vote:", layout="wide")
common.style()
st.logo(str(common.ROOT / "assets" / "logo.svg"), size="large")

page = st.navigation([
    st.Page("views/overview.py", title="Overview", icon=":material/home:", default=True),
    st.Page("views/gate_check.py", title="Gate check", icon=":material/photo_camera:"),
    st.Page("views/officer_review.py", title="Officer review", icon=":material/badge:"),
    st.Page("views/dashboard.py", title="Dashboard", icon=":material/bar_chart:"),
    st.Page("views/evaluation.py", title="Evaluation", icon=":material/fact_check:"),
    st.Page("views/how_it_works.py", title="How it works", icon=":material/info:"),
], position="top")

try:
    nv = common.visitor()
except Exception as e:  # missing models or a broken install: a clear message instead of a traceback
    common.note(f"Could not start NeuralVote: {e}\n\nCheck that the models folder contains both .onnx files and that "
                "`pip install -r requirements.txt` finished without errors.", ":material/error:")
    st.stop()

common.settings(nv)
counts = st.sidebar.empty()        # filled after the page has run, so the numbers include the latest check
common.clear_button(nv)
common.privacy_note(nv)
page.run()
common.show_counts(nv, counts)
common.footer(nv)
