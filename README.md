# NeuralVote

A face check at the polling gate that stops the same person from voting twice, with a human officer for the unsure cases.

Author: Ashray Poudel

**Live demo:** coming soon <!-- replace with the Streamlit link -->

![Overview page](docs/overview.png)
![Gate check that found a repeat voter](docs/gate_check.png)
![How it works page](docs/how_it_works.png)

## The problem

At a busy polling station, staff cannot remember every face, so one person could come back and vote again. NeuralVote
compares each voter's face with everyone who has already voted at that gate. It gives one of three answers:

- **Allow:** the face is not similar to anyone enrolled.
- **Officer check:** the system is not sure, so an officer checks the ID card.
- **Already voted:** the face matches someone enrolled.

## How it works

![Pipeline diagram](assets/pipeline.svg)

1. YuNet finds the face and five points on it.
2. Blurry, dark, over-bright, small or turned faces are refused.
3. SFace turns the straightened face into 128 numbers, called a face code here.
4. A second photo must show the same person with the head turned. A single printed photo cannot do this.
5. The code is compared with every enrolled voter using cosine similarity (1:N matching).
6. Two thresholds give the answer: below 0.28 is Allow, 0.45 or higher is Already voted, and the rest go to the officer.

## Models

| | YuNet | SFace | Photo-quality network |
|---|---|---|---|
| Job | Finds the face | Makes the face code | Scores photo quality (optional, off by default) |
| Type | CNN, ready-made | CNN, ready-made | Small neural network, written from scratch in NumPy |
| Input | 640 x 640 x 3 in the file; the app sends the photo at up to 960 pixels | 112 x 112 x 3 | 8 measurements |
| Layers | 53 convolution | 27 convolution, 1 fully connected | 3 fully connected (16, 8, 1) |
| Parameters | 53,104 | 9,642,880 | 289 |
| Output | Box, five points, score | 128 numbers | Score from 0 to 1 |

The CNN numbers were read from the ONNX files by `describe_models.py` and are saved in `models/cnn_report.json`.
I did not train the two CNNs. I trained the quality network with hand-written backpropagation and Adam.

## Results

These are small tests. They show that the parts work. They do not prove accuracy.

**Face match (smoke test, not an accuracy claim).** 9 webcam photos of one person gave 36 pairs with similarity from 0.77
to 0.95. All 36 reached the 0.45 threshold. This does not test how well different people are told apart.
Source: `measure_same_person.py`, `models/same_person_report.json`.

**Photo-quality network.** Tested on 2,425 artificially damaged copies of those 9 photos. Copies of a photo used for
testing were never used for training.

| | Fixed rules | Quality network |
|---|---|---|
| Correct decisions | 73.3% | 88.9% |
| Bad photos let through | 10.5% | 11.0% |
| Good photos rejected | 31.5% | 11.2% |

The network rejects far fewer good photos, but lets slightly more bad ones through.
Source: `train_quality_net.py`, `models/quality_net.json`.

## Privacy design

- Photos are processed in memory and never saved. Only face codes and decisions are kept.
- In the public demo (`storage.mode: session`), each browser session has its own database in memory. Visitors cannot see
  each other's data, and no database is written to disk.
- The data is dropped shortly after the tab is closed. The **Clear my session data** button removes it at once.
- The Evaluation page unpacks an uploaded .zip into a temporary folder and deletes it as soon as the run ends.
- For local use at one gate, `storage.mode: file` in `config.yaml` keeps one database file on your computer.

## Limits

- A video replay can beat the head-turn check. So can one front photo plus one side photo of the same person.
- No trained video-liveness model has been built. `record_liveness.py` only records data for one, as numbers.
- Accuracy has not been measured on a large, diverse set of people. Face recognition errors can vary with age, skin tone
  and lighting. This is why the officer band exists.
- There is no shared database for several polling stations, and stored face codes are not encrypted.
- This is a portfolio project, not a system for a real election.

## Run locally

Needs Python 3.12. Run these in the project folder:

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py --server.address localhost
```

You can also use `./run_mac_linux.sh` or double-click `run_windows.bat`, which do all three steps.

To run the tests: `pip install -r requirements-dev.txt`, then `python -m pytest tests`.

`take_photos.py` and `record_liveness.py` open a camera window. On Linux and Windows they need `opencv-python` in place of
`opencv-python-headless`.

## Project structure

```
app.py                    Start file: navigation, settings, footer
views/                    One file per page, plus common.py for shared parts
neuralvote/pipeline.py    The gate check from photo to decision
neuralvote/vision.py      YuNet, SFace and the quality rules
neuralvote/quality_net.py The NumPy network
neuralvote/store.py       SQLite storage, in memory or in a file
neuralvote/uploads.py     Limits for uploaded .zip files
neuralvote/evaluate.py    Error rates and ROC for labelled photos
models/                   Model files, their licences and measured results
config.yaml               Every threshold and setting
tests/                    Automated tests
train_quality_net.py, describe_models.py, measure_same_person.py    Produce the results above
take_photos.py, record_liveness.py    Collect data with a webcam
```

**Built with:** Python, OpenCV, NumPy, Streamlit, SQLite, Plotly, pandas, scikit-learn, pytest.

## License

My code is under the [MIT License](LICENSE). The two ONNX models keep their own licences:
YuNet is [MIT](models/LICENSE-YuNet.txt) and SFace is [Apache-2.0](models/LICENSE-SFace.txt).

## Credits

YuNet and SFace come from the [OpenCV Model Zoo](https://github.com/opencv/opencv_zoo).
