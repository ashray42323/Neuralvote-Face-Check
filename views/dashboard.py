import json

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from neuralvote.pipeline import NEW, REPEAT, REVIEW
from views import common
from views.common import COLORS, GREY, TITLES

nv = common.visitor()
m = nv.cfg["matcher"]
st.title("Dashboard", anchor=False)
events = pd.DataFrame(nv.store.events())
if events.empty:
    common.note("No gate checks yet. The numbers appear here after the first check.")
else:
    groups = {"Allowed": [NEW], "Already voted": [REPEAT], "Sent to officer": [REVIEW],
              "Retakes": ["REJECTED_QUALITY", "NO_FACE", "MULTIPLE_FACES"], "Liveness failed": ["REJECTED_LIVENESS"]}
    for col, (name, decisions) in zip(st.columns(len(groups)), groups.items()):
        col.metric(name, int(events.decision.isin(decisions).sum()))
    times = [t for t in (json.loads(d).get("timings_ms", {}).get("total") for d in events.details) if t]
    if times:
        st.caption(f"Median processing time: {np.median(times):.0f} ms over {len(times)} completed checks.")

    scored = events.dropna(subset=["score"])
    if not scored.empty:
        st.subheader("Similarity to the closest enrolled voter", anchor=False)
        fig = go.Figure()
        for d in (NEW, REVIEW, REPEAT):
            s = scored[scored.decision == d].score
            if len(s):
                fig.add_histogram(x=s, name=TITLES[d], marker_color=COLORS[d], xbins=dict(start=-0.2, end=1, size=0.025))
        for t in (m["new_threshold"], m["repeat_threshold"]):
            fig.add_vline(x=t, line_dash="dash", line_color=GREY)
        fig.update_layout(barmode="stack", height=320, showlegend=True, plot_bgcolor="white", margin=dict(l=8, r=8, t=8, b=8),
                          legend=dict(orientation="h", y=1.02, yanchor="bottom"), xaxis=dict(range=[-0.2, 1], title="Similarity"),
                          yaxis=dict(title="Checks", gridcolor="#E5E5E5", rangemode="tozero",
                                     dtick=1 if len(scored) <= 10 else None))
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
        st.caption("The dashed lines are the two decision thresholds.")

    st.subheader("All checks", anchor=False)
    table = pd.DataFrame({"Check": events.event_id, "Time": [common.clock(t) for t in events.ts], "Booth": events.booth,
                          "Decision": events.decision.map(TITLES), "Similarity": events.score.astype(float).round(3),
                          "Closest voter": events.matched_id})
    st.dataframe(table, hide_index=True, width="stretch")
