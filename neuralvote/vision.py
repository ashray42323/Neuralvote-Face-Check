"""Face detection, alignment, embedding and quality checks.

Models (both from the OpenCV Model Zoo, run on CPU with OpenCV only):
  * YuNet  - face detector, returns a box, 5 landmarks and a confidence score.
  * SFace  - face recognizer, maps an aligned 112x112 face to a 128-d embedding.
"""
from __future__ import annotations

import os
import threading
from dataclasses import dataclass, field
from pathlib import Path

os.environ.setdefault("OPENCV_IO_MAX_IMAGE_PIXELS", "50000000")   # refuse huge images; must be set before importing cv2

import cv2
import numpy as np

from .quality_net import load_if_available, quality_features

ROOT = Path(__file__).resolve().parent.parent

try:  # hide OpenCV backend warnings in the console
    cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_ERROR)
except Exception:
    pass


@dataclass
class Face:
    box: np.ndarray          # x, y, w, h
    landmarks: np.ndarray    # 5x2: right eye, left eye, nose tip, right mouth, left mouth (YuNet order)
    score: float
    raw: np.ndarray          # the 15-value YuNet row (needed by SFace.alignCrop)

    @property
    def size(self) -> float:
        return float(min(self.box[2], self.box[3]))

    @property
    def yaw(self) -> float:
        """Head-turn proxy: horizontal nose offset from the eye midpoint, divided by eye distance.

        About 0 for a frontal face, grows in magnitude as the head turns. The sign depends on the
        turn direction (and on whether the camera image is mirrored).
        """
        re, le, nose = self.landmarks[0], self.landmarks[1], self.landmarks[2]
        eye_dist = max(np.linalg.norm(le - re), 1e-6)
        return float((nose[0] - (re[0] + le[0]) / 2) / eye_dist)


@dataclass
class Quality:
    passed: bool
    face_px: float
    sharpness: float
    brightness: float
    yaw: float
    reasons: list[str] = field(default_factory=list)
    learned_score: float | None = None      # only set when the quality network is switched on

    def as_dict(self) -> dict:
        d = {"passed": self.passed, "face_px": round(self.face_px, 1), "sharpness": round(self.sharpness, 1),
             "brightness": round(self.brightness, 1), "yaw": round(self.yaw, 3), "reasons": self.reasons}
        if self.learned_score is not None:
            d["learned_score"] = round(self.learned_score, 3)
        return d


class FaceEngine:
    """Wraps YuNet + SFace. One instance is shared by every visitor, so it holds no per-visitor settings."""

    def __init__(self, cfg: dict):
        m = cfg["models"]
        d = cfg["detector"]
        self._lock = threading.Lock()        # the OpenCV models are not safe when two sessions call them at once
        self.max_side = d.get("max_side", 960)
        self.detector = cv2.FaceDetectorYN.create(str(ROOT / m["detector"]), "", (320, 320),
                                                  d["score_threshold"], d["nms_threshold"], 5000)
        self.recognizer = cv2.FaceRecognizerSF.create(str(ROOT / m["recognizer"]), "")
        self.quality_net = load_if_available(ROOT / cfg["quality"].get("learned_model", "models/quality_net.npz"))

    # ---------- detection ----------
    def _prepare(self, img: np.ndarray) -> np.ndarray:
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        h, w = img.shape[:2]
        s = self.max_side / max(h, w)
        if s < 1:
            img = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
        return img

    def detect(self, img: np.ndarray) -> tuple[np.ndarray, list[Face]]:
        """Return the (possibly resized) image and all detected faces, largest first."""
        img = self._prepare(img)
        h, w = img.shape[:2]
        with self._lock:                     # setInputSize and detect must stay together
            self.detector.setInputSize((w, h))
            _, rows = self.detector.detect(img)
        faces = []
        if rows is not None:
            for row in rows:
                faces.append(Face(box=row[:4].copy(), landmarks=row[4:14].reshape(5, 2).copy(),
                                  score=float(row[14]), raw=row.copy()))
        faces.sort(key=lambda f: f.box[2] * f.box[3], reverse=True)
        return img, faces

    # ---------- alignment + embedding ----------
    def align(self, img: np.ndarray, face: Face) -> np.ndarray:
        """Similarity-transform the face so the 5 landmarks sit at fixed positions (112x112)."""
        with self._lock:
            return self.recognizer.alignCrop(img, face.raw)

    def embed(self, aligned: np.ndarray) -> np.ndarray:
        """128-d SFace embedding, L2-normalised so cosine similarity = dot product."""
        with self._lock:
            v = self.recognizer.feature(aligned).astype(np.float32).ravel()
        return v / (np.linalg.norm(v) + 1e-12)

    # ---------- quality ----------
    def quality(self, face: Face, aligned: np.ndarray, q: dict, check_pose: bool = True) -> Quality:
        """q = the "quality" section of the caller's own config, so visitors can use different thresholds."""
        grey = cv2.cvtColor(aligned, cv2.COLOR_BGR2GRAY)
        sharp = float(cv2.Laplacian(grey, cv2.CV_64F).var())
        bright = float(grey.mean())
        reasons = []
        score = None
        if q.get("use_learned", False) and self.quality_net is not None:
            score = float(self.quality_net.predict(quality_features(face, aligned))[0])
        if face.size < q["min_face_px"]:
            reasons.append(f"face too small ({face.size:.0f}px < {q['min_face_px']}px), step closer")
        if score is not None:                    # the network replaces the sharpness and brightness rules
            if score < q["learned_min_score"]:
                reasons.append(f"photo quality too low (score {score:.2f} < {q['learned_min_score']:.2f})"
                               ", hold still and face the light")
        else:
            if sharp < q["min_sharpness"]:
                reasons.append(f"image blurry (sharpness {sharp:.0f} < {q['min_sharpness']}), hold still")
            if bright < q["min_brightness"]:
                reasons.append(f"too dark (brightness {bright:.0f}), improve the lighting")
            if bright > q["max_brightness"]:
                reasons.append(f"over-exposed (brightness {bright:.0f}), reduce the light")
        if check_pose and abs(face.yaw) > q["max_abs_yaw"]:
            reasons.append(f"head turned (yaw {face.yaw:+.2f}), look straight at the camera")
        return Quality(not reasons, face.size, sharp, bright, face.yaw, reasons, score)


def decode_image(data: bytes) -> np.ndarray | None:
    """Image bytes -> BGR picture, or None if it is not a readable image or is too large."""
    try:
        return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    except cv2.error:
        return None


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b))


def draw(img: np.ndarray, faces: list[Face], label: str | None = None, color=(60, 60, 60)) -> np.ndarray:
    """Annotated copy of the frame: box, landmarks and a label on a filled tag (readable on any background)."""
    out = img.copy()
    scale = max(0.6, min(2.0, out.shape[1] / 600))   # label size follows image width
    for i, f in enumerate(faces):
        x, y, w, h = f.box.astype(int)
        c = color if i == 0 else (150, 150, 150)
        cv2.rectangle(out, (x, y), (x + w, y + h), c, max(2, int(3 * scale)))
        for (lx, ly) in f.landmarks.astype(int):
            cv2.circle(out, (lx, ly), max(2, int(3 * scale)), (0, 220, 255), -1)
        if i == 0 and label:
            (tw, th), base = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7 * scale, 2)
            ty = max(th + 10, y - 6)
            cv2.rectangle(out, (x, ty - th - 8), (x + tw + 10, ty + base - 2), c, -1)
            cv2.putText(out, label, (x + 5, ty - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.7 * scale, (255, 255, 255), 2, cv2.LINE_AA)
    return out
