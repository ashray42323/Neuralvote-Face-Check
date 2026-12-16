import streamlit as st

from views import common

nv = common.visitor()


def decide(review_id: int, approve: bool) -> None:
    nv.store.resolve_review(review_id, approve, st.session_state.booth, st.session_state.get(f"note_{review_id}", ""))


st.title("Officer review", anchor=False)
st.write("These faces were similar to an enrolled voter, but not similar enough to be sure. "
         "The officer checks the ID card and decides.")
pending = nv.store.pending_reviews()
if not pending:
    common.note("No cases are waiting.", ":material/check:")
for r in pending:
    info = nv.store.voter_info(r["matched_id"])
    where = f", who checked in at {common.clock(info['created_at'])}" if info else ""
    rid = r["review_id"]
    with st.container(border=True):
        st.markdown(f"**Case {rid}** at {common.clock(r['ts'])}")
        st.write(f"Similarity {r['score']:.2f} to voter `{r['matched_id']}`{where}.")
        st.text_input("Officer note (optional)", key=f"note_{rid}", max_chars=200)
        with st.container(horizontal=True):
            st.button("Different person: allow", key=f"allow_{rid}", type="primary", on_click=decide, args=(rid, True))
            st.button("Same person: already voted", key=f"stop_{rid}", on_click=decide, args=(rid, False))
