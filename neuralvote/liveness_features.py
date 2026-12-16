"""Turns one detected face into a row of plain numbers for the video-liveness models.

Privacy rule: only these numbers are ever written to disk, never a frame or a face crop.
All positions are divided by the frame or box size, so they do not depend on the camera resolution.
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from .vision import Face

POINTS = ["right_eye", "left_eye", "nose", "right_mouth", "left_mouth"]      # YuNet order
FEATURES = ["yaw", "eye_dist", "nose_mouth_ratio", "box_x", "box_y", "box_w", "box_h", "det_score"]
FEATURES += [f"{p}_{axis}" for p in POINTS for axis in ("x", "y")]
META = ["session", "person", "label", "kind", "clip", "frame", "t", "face_found"]


def frame_features(face: Face, frame_w: int, frame_h: int) -> dict[str, float]:
    x, y, w, h = (float(v) for v in face.box)
    lm = face.landmarks.astype(float)
    eye_dist = max(float(np.linalg.norm(lm[1] - lm[0])), 1e-6)
    nose_mouth = float(np.linalg.norm((lm[3] + lm[4]) / 2 - lm[2]))
    values = [face.yaw, eye_dist / frame_w, nose_mouth / eye_dist,
              (x + w / 2) / frame_w, (y + h / 2) / frame_h, w / frame_w, h / frame_h, face.score]
    values += ((lm - [x, y]) / [max(w, 1e-6), max(h, 1e-6)]).ravel().tolist()
    return dict(zip(FEATURES, values))


def write_clip(path: str | Path, meta: dict, rows: list[dict]) -> None:
    """One CSV per clip. Frames where no face was found keep their row, with empty feature cells."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "x", newline="") as f:             # "x": never overwrite an earlier clip
        w = csv.DictWriter(f, META + FEATURES, restval="")
        w.writeheader()
        for i, row in enumerate(rows):
            w.writerow({**meta, "frame": i, **{k: round(v, 6) if isinstance(v, float) else v for k, v in row.items()}})
