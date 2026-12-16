import pandas as pd
import streamlit as st

from views import common

st.title("How it works", anchor=False)
common.diagram()
st.markdown("""
1. **Find the face.** YuNet returns a box and five points: the eyes, the nose and the corners of the mouth.
2. **Check quality.** Photos that are blurry, too dark, too bright, too small or turned away are refused.
3. **Make a face code.** The face is straightened to 112 x 112 pixels and SFace turns it into 128 numbers.
4. **Check the head turn.** The second photo must show the same person with the head turned. A single printed photo cannot do this.
5. **Compare.** The code is compared with every enrolled voter using cosine similarity.
6. **Decide.** Low similarity: allow. High similarity: already voted. In between: an officer checks the ID card.
""")

cnn = common.read_report("cnn_report.json")             # written by describe_models.py
if cnn:
    y, s = cnn["YuNet"], cnn["SFace"]
    size = lambda r: f"{r['input'][3]} x {r['input'][2]}, {r['input'][1]} colour channels"
    st.subheader("The two ready-made CNNs", anchor=False)
    st.table(pd.DataFrame({
        "YuNet": ["Finds the face", size(y), str(y["conv_layers"]), str(y["fully_connected_layers"]), f"{y['parameters']:,}",
                  "Per face: box (4), five points (10), score (1)"],
        "SFace": ["Turns a face into a code", size(s), str(s["conv_layers"]), str(s["fully_connected_layers"]),
                  f"{s['parameters']:,}", f"{s['outputs']['fc1'][1]} numbers"],
    }, index=["Job", "Input size in the file", "Convolution layers", "Fully connected layers", "Parameters", "Output"]))
    st.caption("Counted from the ONNX files. Both models come from the OpenCV Model Zoo and were not trained in this project. "
               "The app gives YuNet the whole photo, reduced to at most "
               f"{common.visitor().cfg['detector']['max_side']} pixels on the longest side.")

q = common.read_report("quality_net.json")              # written by train_quality_net.py
if q:
    net, rules = q["network"]["unseen photos"], q["rules"]
    pct = lambda v: f"{v:.1%}"
    st.subheader("The photo-quality network", anchor=False)
    st.write("A small network written from scratch in NumPy, including backpropagation. It reads 8 measurements of a photo and "
             "predicts how well the face code will survive. It is optional and off by default (Settings, Camera tuning).")
    st.markdown(f"""
- **Accuracy:** it judged {pct(net['accuracy'])} of the test copies correctly, and the fixed rules judged {pct(rules['accuracy'])} correctly.
- **Bad photos let through:** it accepted {pct(net['bad_let_through'])} of the bad copies, and the fixed rules accepted {pct(rules['bad_let_through'])} (lower is better).
- **Good photos rejected:** it refused {pct(net['good_rejected'])} of the good copies, and the fixed rules refused {pct(rules['good_rejected'])} (lower is better).
- **Average error:** its score was off by {net['mean_abs_error']:.3f} on average, on a scale from 0 to 1.
""")
    st.caption(f"Tested on {q['copies_scored']:,} artificially damaged copies of {q['photos']} photos of {q['people']} "
               f"{'person' if q['people'] == 1 else 'people'}. Too small to prove accuracy.")

p = common.read_report("same_person_report.json")       # written by measure_same_person.py
if p:
    st.subheader("Face-match smoke test", anchor=False)
    st.write(f"{p['photos']} webcam photos of {p['people']} {'person' if p['people'] == 1 else 'people'} gave {p['same_person_pairs']} pairs. Their similarity was "
             f"{p['min']:.2f} to {p['max']:.2f}, and {p['pairs_at_or_above_threshold']} of {p['same_person_pairs']} pairs reached the "
             f"{p['repeat_threshold']:.2f} threshold. This shows that the pipeline runs. It is not an accuracy claim, and it "
             "does not test how well different people are told apart.")

st.subheader("Known limits", anchor=False)
st.markdown("""
- **Liveness can be beaten.** A video replay can pass, and so can one front photo plus one side photo of the same person. A trained video model (such as an LSTM) has not been built.
- **Accuracy is not known.** It has not been measured on a large, diverse set of people.
- **Not everyone is treated equally by face recognition.** Errors can vary with age, skin tone and lighting.
- **An officer is still needed.** The middle band exists because the system can be unsure, so a person makes that decision.
- **One gate only.** There is no shared database for several polling stations, and stored face codes are not encrypted.
""")
