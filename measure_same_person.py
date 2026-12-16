"""Small smoke test: how similar are photos of the same person? Saves numbers only, never photos.

Run:   python measure_same_person.py       (uses the photos in sample_faces/)

It does not measure how well different people are told apart. The Evaluation page does that, and needs
photos of two or more people.
"""
from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np

from neuralvote.evaluate import embed_folder
from neuralvote.pipeline import load_config
from neuralvote.vision import FaceEngine

ROOT = Path(__file__).resolve().parent


def main() -> None:
    cfg = load_config()
    items, E, labels, failed = embed_folder(FaceEngine(cfg), ROOT / "sample_faces")
    scores = np.array([E[i] @ E[j] for i, j in itertools.combinations(range(len(labels)), 2) if labels[i] == labels[j]])
    if len(scores) == 0:
        raise SystemExit("Needs at least two usable photos of one person in sample_faces/.")
    t = cfg["matcher"]["repeat_threshold"]
    report = {"photos": len(items), "photos_with_a_face": len(items) - len(failed), "people": len(set(labels)),
              "same_person_pairs": len(scores), "min": round(float(scores.min()), 3),
              "median": round(float(np.median(scores)), 3), "max": round(float(scores.max()), 3),
              "repeat_threshold": t, "pairs_at_or_above_threshold": int((scores >= t).sum())}
    out = ROOT / "models" / "same_person_report.json"
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(out.read_text())


if __name__ == "__main__":
    main()
