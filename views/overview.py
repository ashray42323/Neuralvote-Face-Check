import streamlit as st

from views import common

st.title("NeuralVote")
st.markdown("#### A face check at the polling gate that stops the same person from voting twice.")

facts = [("Three clear answers", "Allow, Officer check or Already voted. When the system is not sure, a person decides."),
         ("No photos kept", "A face becomes a code of 128 numbers. The photo itself is never saved."),
         ("Runs on a normal computer", "Two neural networks find and compare faces. No graphics card is needed.")]
for col, (title, text) in zip(st.columns(3), facts):
    with col.container(border=True, height="stretch"):
        st.markdown(f"**{title}**")
        st.write(text)

with st.container(horizontal=True):
    if st.button("Try the gate check", type="primary", icon=":material/photo_camera:"):
        st.switch_page("views/gate_check.py")
    if st.button("How it works", icon=":material/info:"):
        st.switch_page("views/how_it_works.py")

st.subheader("From photo to decision")
common.diagram()
