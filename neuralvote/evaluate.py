"""Verification evaluation on a labelled face folder.

Accepted layouts
  data/<person>/<any>.jpg            (one sub-folder per person)
  data/<person>_<n>.jpg              (flat folder, identity = text before the last underscore)

Every pair of usable images is scored with cosine similarity:
  genuine pair  = same person   (in NeuralVote: a person coming back to vote again)
  impostor pair = two different people (a new voter who happens to look similar to someone)

Metrics
  FAR (false accept rate)  = impostor pairs scored >= t   -> a NEW voter would be wrongly blocked
  FRR (false reject rate)  = genuine pairs scored  <  t   -> a REPEAT voter would slip through
  EER = the point where FAR == FRR;  ROC-AUC = ranking quality over all thresholds.
Caveat: pairs that share an image are not independent, so confidence intervals are optimistic.
"""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve

from .vision import decode_image

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".pgm", ".webp"}


def list_images(root: str | Path) -> list[tuple[str, Path]]:
    root = Path(root)
    items = []
    for p in sorted(root.rglob("*")):
        if p.suffix.lower() not in IMG_EXT:
            continue
        if p.parent != root:
            ident = p.parent.name
        else:
            stem = p.stem
            ident = stem.rsplit("_", 1)[0] if "_" in stem else stem
        items.append((ident.lower(), p))
    return items


@dataclass
class EvalResult:
    n_images: int
    n_used: int
    n_identities: int
    failed: list            # (path, reason) for images that could not be used (failure to enrol)
    labels: list            # identity per used image
    genuine: np.ndarray     # similarity scores of same-person pairs
    impostor: np.ndarray    # similarity scores of different-person pairs
    auc: float
    eer: float
    eer_threshold: float
    fpr: np.ndarray
    tpr: np.ndarray
    thresholds: np.ndarray


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson interval for a proportion k/n (works for k = 0)."""
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def embed_folder(engine, root, quality: dict | None = None, progress=None):
    items = list_images(root)
    embs, labels, failed = [], [], []
    for i, (ident, path) in enumerate(items):
        if progress:
            progress((i + 1) / len(items))
        name = path.relative_to(root).as_posix()
        img = decode_image(path.read_bytes())
        if img is None:
            failed.append((name, "unreadable or too large")); continue
        img, faces = engine.detect(img)
        if not faces:
            failed.append((name, "no face detected")); continue
        aligned = engine.align(img, faces[0])
        if quality is not None:
            q = engine.quality(faces[0], aligned, quality)
            if not q.passed:
                failed.append((name, "quality: " + "; ".join(q.reasons))); continue
        embs.append(engine.embed(aligned)); labels.append(ident)
    return items, np.array(embs), labels, failed


def evaluate(engine, root, quality: dict | None = None, progress=None) -> EvalResult:
    """Pass the "quality" section of a config to drop bad photos first, or None to use every photo."""
    items, E, labels, failed = embed_folder(engine, root, quality, progress)
    if len(labels) < 2:
        raise ValueError("Need at least two usable face images.")
    S = E @ E.T
    gen, imp = [], []
    for i, j in itertools.combinations(range(len(labels)), 2):
        (gen if labels[i] == labels[j] else imp).append(S[i, j])
    gen, imp = np.array(gen), np.array(imp)
    if len(gen) == 0 or len(imp) == 0:
        raise ValueError("Need at least one genuine and one impostor pair (2+ people, 2+ photos of someone).")
    y = np.r_[np.ones(len(gen)), np.zeros(len(imp))]
    s = np.r_[gen, imp]
    fpr, tpr, thr = roc_curve(y, s)
    fnr = 1 - tpr
    k = int(np.nanargmin(np.abs(fnr - fpr)))
    return EvalResult(len(items), len(labels), len(set(labels)), failed, labels, gen, imp,
                      float(roc_auc_score(y, s)), float((fpr[k] + fnr[k]) / 2), float(thr[k]), fpr, tpr, thr)


def rates_at(res: EvalResult, t: float) -> dict:
    fa = int((res.impostor >= t).sum()); fr = int((res.genuine < t).sum())
    return {"threshold": t,
            "FAR": fa / len(res.impostor), "FAR_95CI": wilson(fa, len(res.impostor)), "false_accepts": fa,
            "FRR": fr / len(res.genuine), "FRR_95CI": wilson(fr, len(res.genuine)), "false_rejects": fr}


def zones(res: EvalResult, t_new: float, t_repeat: float) -> dict:
    """What the 3-way NeuralVote decision would do with each kind of pair."""
    def split(x):
        n = len(x)
        return {"REPEAT": float((x >= t_repeat).sum() / n), "REVIEW": float(((x >= t_new) & (x < t_repeat)).sum() / n),
                "NEW": float((x < t_new).sum() / n), "n": n}
    return {"same_person (should be REPEAT)": split(res.genuine),
            "different_people (should be NEW)": split(res.impostor)}


def threshold_for_far(res: EvalResult, target: float) -> float:
    """Lowest threshold whose observed FAR on impostor pairs is <= target."""
    s = np.sort(res.impostor)[::-1]
    k = int(math.floor(target * len(s)))
    return float(s[k] + 1e-6) if k < len(s) else float(s[-1])
