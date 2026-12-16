import tempfile

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from neuralvote.evaluate import evaluate, rates_at, threshold_for_far, zones
from neuralvote.uploads import MAX_IMAGES, MAX_ZIP_MB, unpack_photos
from views import common
from views.common import GREY

ss = st.session_state
nv = common.visitor()
m = nv.cfg["matcher"]

st.title("Evaluation", anchor=False)
st.write("Measure the face match on your own photos. Every pair of photos is compared: two photos of one person should "
         "score high, and photos of two people should score low.")
with st.container(border=True):
    st.markdown(f"Upload a .zip with one folder per person, or files named `anna_1.jpg`, `anna_2.jpg`, `ben_1.jpg`. "
                f"You need at least two people. Limits: {MAX_ZIP_MB} MB and {MAX_IMAGES} photos.")
    upload = st.file_uploader("Photos (.zip)", ["zip"], key=f"zip_{ss.zip_n}")
    drop_bad = st.checkbox("Leave out photos that fail the quality checks")
    st.caption("Use only photos of people who agreed. This page unpacks the .zip into a temporary folder and deletes it "
               "as soon as the run ends.")
    run = st.button("Run evaluation", type="primary", disabled=upload is None)

if run and upload is not None:
    ss.pop("eval", None)
    bar = st.progress(0.0, text="Reading photos...")
    try:
        with tempfile.TemporaryDirectory() as tmp:          # deleted when this block ends, also after an error
            unpack_photos(upload, tmp)
            ss["eval"] = evaluate(nv.engine, tmp, nv.cfg["quality"] if drop_bad else None,
                                  progress=lambda done: bar.progress(done, text="Reading photos..."))
    except ValueError as e:
        common.note(str(e), ":material/error:")
    bar.empty()

res = ss.get("eval")
if res is not None:
    pct = lambda v: f"{v:.1%}"
    st.subheader("Results", anchor=False)
    values = {"Photos used": f"{res.n_used} of {res.n_images}", "People": res.n_identities,
              "Same-person pairs": len(res.genuine), "Different-person pairs": len(res.impostor),
              "ROC-AUC": f"{res.auc:.3f}", "Equal error rate": pct(res.eer)}
    for col, (name, v) in zip(st.columns(3) + st.columns(3), values.items()):
        col.metric(name, v)
    st.caption("Results on a few people are a sanity check, not proof of accuracy.")
    if res.failed:
        with st.expander(f"{len(res.failed)} photos could not be used"):
            st.dataframe(pd.DataFrame(res.failed, columns=["Photo", "Reason"]), hide_index=True, width="stretch")

    layout = dict(height=320, plot_bgcolor="white", margin=dict(l=8, r=8, t=8, b=8), legend=dict(orientation="h", y=1.02, yanchor="bottom"))
    a, b = st.columns(2)
    with a:
        st.markdown("**Similarity of all pairs**")
        fig = go.Figure()
        for x, name, color in ((res.impostor, "Different people", "#BBBBBB"), (res.genuine, "Same person", "#333333")):
            fig.add_histogram(x=x, name=name, marker_color=color, opacity=0.75, histnorm="probability", xbins=dict(size=0.02))
        for t in (m["new_threshold"], m["repeat_threshold"]):
            fig.add_vline(x=t, line_dash="dash", line_color=GREY)
        fig.update_layout(**layout, barmode="overlay", xaxis_title="Similarity", yaxis_title="Share of pairs")
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
    with b:
        st.markdown("**ROC curve**")
        fig = go.Figure(go.Scatter(x=res.fpr, y=res.tpr, mode="lines", line_color="#333333"))
        fig.add_scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(dash="dot", color="#BBBBBB"))
        fig.update_layout(**layout, showlegend=False, xaxis_title="New voters wrongly stopped", yaxis_title="Repeat voters caught")
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})

    st.markdown("**Error rates at key thresholds**")
    rows = []
    for t in sorted({m["new_threshold"], 0.363, m["repeat_threshold"], round(res.eer_threshold, 3)}):
        r = rates_at(res, t)
        ci = lambda k: f"{pct(r[k][0])} to {pct(r[k][1])}"
        rows.append({"Threshold": f"{t:.3f}", "New voters wrongly stopped (FAR)": f"{pct(r['FAR'])} ({r['false_accepts']})",
                     "FAR 95% range": ci("FAR_95CI"), "Repeat voters missed (FRR)": f"{pct(r['FRR'])} ({r['false_rejects']})",
                     "FRR 95% range": ci("FRR_95CI")})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.caption("0.363 is the same-person threshold that OpenCV publishes for SFace. A wide range means there are too few pairs to be sure.")

    st.markdown("**What the three answers would be**")
    z = zones(res, m["new_threshold"], m["repeat_threshold"])
    names = ["Same person (should be Already voted)", "Different people (should be Allow)"]
    st.dataframe(pd.DataFrame([{"Pairs": name, "Allow": pct(v["NEW"]), "Officer check": pct(v["REVIEW"]),
                                "Already voted": pct(v["REPEAT"]), "Number of pairs": v["n"]}
                               for name, v in zip(names, z.values())]), hide_index=True, width="stretch")
    st.caption(f"To wrongly stop at most 1% of these different-person pairs, the upper threshold would be "
               f"{threshold_for_far(res, 0.01):.3f}. Trust this only with hundreds of different-person pairs.")
