"""The gate-check pipeline: detect -> quality -> liveness -> embed -> match -> decide -> log."""
from __future__ import annotations

import copy
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml

from .store import MEMORY, Store
from .vision import FaceEngine, cosine, draw

ROOT = Path(__file__).resolve().parent.parent

NEW, REPEAT, REVIEW = "NEW", "REPEAT", "REVIEW"
REJ_Q, REJ_L, NO_FACE, MULTI = "REJECTED_QUALITY", "REJECTED_LIVENESS", "NO_FACE", "MULTIPLE_FACES"

MESSAGES = {
    NEW: "New voter. Allowed to vote; the face code is enrolled.",
    REPEAT: "Already voted. Stop and call the officer.",
    REVIEW: "Not sure. The officer checks the ID card.",
    REJ_Q: "This photo cannot be used:",
    REJ_L: "The head-turn check did not pass:",
    NO_FACE: "Please look at the camera.",
    MULTI: "More than one face is in the photo.",
}


def load_config(path: str | Path | None = None) -> dict:
    with open(path or ROOT / "config.yaml") as f:
        return yaml.safe_load(f)


@dataclass
class GateResult:
    decision: str
    message: str
    score: float | None = None
    matched_id: str | None = None
    voter_id: str | None = None
    event_id: int | None = None
    review_id: int | None = None
    quality: dict | None = None
    liveness: dict | None = None
    top_scores: list = field(default_factory=list)
    timings_ms: dict = field(default_factory=dict)
    annotated: np.ndarray | None = None


def open_store(cfg: dict) -> Store:
    """"session" = a private database in memory; "file" = one database file on this computer."""
    mode = cfg["storage"].get("mode", "session")
    if mode == "session":
        return Store(MEMORY)
    if mode == "file":
        return Store(ROOT / cfg["storage"]["database"])
    raise ValueError(f'storage.mode must be "session" or "file", not "{mode}"')


class NeuralVote:
    """One visitor's pipeline: own settings and voters. The heavy engine can be shared between visitors."""

    def __init__(self, cfg: dict | None = None, engine: FaceEngine | None = None, store: Store | None = None):
        self.cfg = copy.deepcopy(cfg) if cfg is not None else load_config()
        self.engine = engine or FaceEngine(self.cfg)
        self.store = store or open_store(self.cfg)

    # ---------- matching ----------
    def match(self, emb: np.ndarray) -> tuple[str, float | None, str | None, list]:
        """Compare one embedding with every enrolled voter (1:N search) and apply the two thresholds."""
        ids, gallery = self.store.gallery()
        if len(ids) == 0:
            return NEW, None, None, []
        sims = gallery @ emb                                   # cosine similarity to every voter
        order = np.argsort(-sims)[:3]
        top = [(ids[i], float(sims[i])) for i in order]
        best_id, best = top[0]
        m = self.cfg["matcher"]
        if best >= m["repeat_threshold"]:
            return REPEAT, best, best_id, top
        if best < m["new_threshold"]:
            return NEW, best, best_id, top
        return REVIEW, best, best_id, top

    # ---------- one face from one frame ----------
    def _single_face(self, img: np.ndarray, check_pose: bool = True):
        t0 = time.perf_counter()
        img, faces = self.engine.detect(img)
        t1 = time.perf_counter()
        if not faces:
            return img, None, None, None, NO_FACE, {"detect": (t1 - t0) * 1000}
        ratio = self.cfg["detector"].get("multi_face_ratio", 0.6)
        if len(faces) > 1 and faces[1].size > ratio * faces[0].size:   # a second, similar-size face = 2 people
            return img, faces, None, None, MULTI, {"detect": (t1 - t0) * 1000}
        face = faces[0]
        aligned = self.engine.align(img, face)
        q = self.engine.quality(face, aligned, self.cfg["quality"], check_pose=check_pose)
        t2 = time.perf_counter()
        return img, faces, aligned, q, None, {"detect": (t1 - t0) * 1000, "align_quality": (t2 - t1) * 1000}

    # ---------- liveness: two-shot head-turn challenge ----------
    def liveness(self, front_img: np.ndarray, turn_img: np.ndarray, front_emb: np.ndarray) -> dict:
        """A real person can turn their head; a single printed photo held up to the camera cannot.

        Shot 1 must be roughly frontal; shot 2 must show the SAME person with the head clearly turned.
        Limitation: a video replay, or one front and one side photo of the same person, could pass this check.
        """
        L = self.cfg["liveness"]
        img, faces = self.engine.detect(turn_img)
        if not faces:
            return {"passed": False, "reason": "no face in the head-turn shot"}
        f = faces[0]
        emb2 = self.engine.embed(self.engine.align(img, f))
        same = cosine(front_emb, emb2)
        _, f1 = self.engine.detect(front_img)
        yaw1 = f1[0].yaw if f1 else 0.0
        res = {"front_yaw": round(yaw1, 3), "turn_yaw": round(f.yaw, 3), "same_person_sim": round(same, 3)}
        if abs(yaw1) > L["max_front_yaw"]:
            res.update(passed=False, reason="first shot is not frontal")
        elif abs(f.yaw) < L["min_turn_yaw"]:
            res.update(passed=False, reason=f"head not turned enough (|yaw| {abs(f.yaw):.2f} < {L['min_turn_yaw']})")
        elif same < L["same_person_min_sim"]:
            res.update(passed=False, reason="the two shots do not show the same person")
        else:
            res.update(passed=True, reason="head turn detected, same person in both shots")
        return res

    # ---------- full gate check ----------
    def check(self, img: np.ndarray, booth: str = "Booth-1", turn_img: np.ndarray | None = None,
              enroll_new: bool = True) -> GateResult:
        t_start = time.perf_counter()
        img, faces, aligned, q, early, tm = self._single_face(img)
        if early:
            ev = self.store.log(booth, early, None, None, {"timings_ms": tm})
            return GateResult(early, MESSAGES[early], event_id=ev, timings_ms=tm,
                              annotated=draw(img, faces or [], early))
        if not q.passed:
            ev = self.store.log(booth, REJ_Q, None, None, {"quality": q.as_dict(), "timings_ms": tm})
            return GateResult(REJ_Q, f"{MESSAGES[REJ_Q]} {'; '.join(q.reasons)}.", event_id=ev,
                              quality=q.as_dict(), timings_ms=tm, annotated=draw(img, faces, "retake"))
        t = time.perf_counter()
        emb = self.engine.embed(aligned)
        tm["embed"] = (time.perf_counter() - t) * 1000

        live = None
        if self.cfg["liveness"]["enabled"] and turn_img is not None:
            live = self.liveness(img, turn_img, emb)
            if not live["passed"]:
                ev = self.store.log(booth, REJ_L, None, None, {"quality": q.as_dict(), "liveness": live, "timings_ms": tm})
                return GateResult(REJ_L, f"{MESSAGES[REJ_L]} {live['reason']}.", event_id=ev,
                                  quality=q.as_dict(), liveness=live, timings_ms=tm, annotated=draw(img, faces, "liveness?"))

        t = time.perf_counter()
        decision, score, matched, top = self.match(emb)
        tm["match"] = (time.perf_counter() - t) * 1000
        tm["total"] = (time.perf_counter() - t_start) * 1000
        details = {"quality": q.as_dict(), "liveness": live, "top3": top, "timings_ms": tm}
        ev = self.store.log(booth, decision, score, matched, details)
        res = GateResult(decision, MESSAGES[decision], score, matched, event_id=ev, quality=q.as_dict(),
                         liveness=live, top_scores=top, timings_ms=tm)
        if decision == NEW and enroll_new:
            res.voter_id = self.store.enroll(emb, booth)
        elif decision == REVIEW:
            res.review_id = self.store.add_review(ev, score, matched, emb)
        label = {NEW: "NEW", REPEAT: "ALREADY VOTED", REVIEW: "OFFICER CHECK"}[decision]
        if score is not None:
            label += f"  sim={score:.2f}"
        bgr = {NEW: (50, 125, 46), REPEAT: (40, 40, 198), REVIEW: (0, 138, 224)}[decision]
        res.annotated = draw(img, faces, label, bgr)
        return res
