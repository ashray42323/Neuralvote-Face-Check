"""Train the photo-quality network and compare it with the hand-set rules.

Run:   python train_quality_net.py                (uses the consented photos in sample_faces/)

1. Each clean photo is damaged about 300 times IN MEMORY (nothing is written to disk).
2. Target for a copy = cosine similarity between its SFace embedding and the clean photo's embedding.
3. Grouped cross-validation: all copies of a photo are in the training part or in the test part, never both.
4. The final network is trained on all photos and saved to models/quality_net.npz (weights only).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

from neuralvote.evaluate import list_images
from neuralvote.pipeline import load_config
from neuralvote.quality_net import QualityNet, quality_features
from neuralvote.vision import FaceEngine, cosine

ROOT = Path(__file__).resolve().parent
KINDS = ["none", "blur", "motion", "dark", "bright", "contrast", "lowres", "far", "noise", "jpeg"]
MIN_PHOTOS = 4


# ---------- damage ----------
def damage(img: np.ndarray, kind: str, rng: np.random.Generator) -> np.ndarray:
    """One damaged copy with a random strength. Input and output are 8-bit BGR images."""
    h, w = img.shape[:2]
    if kind == "blur":
        return cv2.GaussianBlur(img, (0, 0), rng.uniform(0.5, 9))
    if kind == "motion":
        n = int(rng.integers(3, 46))
        k = np.zeros((n, n), np.float32); k[n // 2] = 1
        k = cv2.warpAffine(k, cv2.getRotationMatrix2D(((n - 1) / 2, (n - 1) / 2), rng.uniform(0, 180), 1), (n, n))
        return cv2.filter2D(img, -1, k / max(k.sum(), 1e-6), borderType=cv2.BORDER_REPLICATE)
    if kind == "dark":
        return cv2.convertScaleAbs(img, alpha=rng.uniform(0.04, 0.8))
    if kind == "bright":
        return cv2.convertScaleAbs(img, alpha=rng.uniform(1.1, 3.0), beta=rng.uniform(0, 110))
    if kind == "contrast":
        a = rng.uniform(0.05, 0.8)
        return cv2.convertScaleAbs(img, alpha=a, beta=float(img.mean()) * (1 - a))
    if kind == "lowres":                       # detail lost, but the face stays the same size in the picture
        s = rng.uniform(0.04, 0.6)
        small = cv2.resize(img, (max(8, int(w * s)), max(8, int(h * s))), interpolation=cv2.INTER_AREA)
        return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    if kind == "far":                          # the person stands further away: a smaller face
        s = rng.uniform(0.1, 0.9)
        return cv2.resize(img, (max(32, int(w * s)), max(32, int(h * s))), interpolation=cv2.INTER_AREA)
    if kind == "noise":
        return np.clip(img + rng.normal(0, rng.uniform(3, 80), img.shape), 0, 255).astype(np.uint8)
    if kind == "jpeg":
        return cv2.imdecode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(2, 60))])[1], cv2.IMREAD_COLOR)
    return img.copy()


def damage_mix(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """One kind of damage, or (30% of the time) two on top of each other, as in real bad photos."""
    for kind in rng.choice(KINDS, size=2 if rng.random() < 0.3 else 1, replace=False):
        img = damage(img, kind, rng)
    return img


# ---------- dataset ----------
def build_dataset(engine: FaceEngine, cfg: dict, folder: str | Path, copies: int, seed: int) -> dict:
    X, y, photo, rule_ok, other_ok, people, skipped = [], [], [], [], [], [], []
    undetected = 0
    q = cfg["quality"]
    items = list_images(folder)
    for person, path in items:
        img = cv2.imread(str(path))
        faces = []
        if img is not None:
            img, faces = engine.detect(img)
        if not faces:
            skipped.append((path.name, "no face found")); continue
        ratio = cfg["detector"].get("multi_face_ratio", 0.6)
        if len(faces) > 1 and faces[1].size > ratio * faces[0].size:
            skipped.append((path.name, "more than one face")); continue
        aligned = engine.align(img, faces[0])
        check = engine.quality(faces[0], aligned, q)
        if not check.passed:                                   # the reference photo itself must be clean
            skipped.append((path.name, "not clean: " + "; ".join(check.reasons))); continue
        clean, box = engine.embed(aligned), faces[0].box
        g = len(people)
        people.append(person)
        rng = np.random.default_rng([seed, g])
        for _ in range(copies):
            bad = damage_mix(img, rng)
            scale = bad.shape[1] / img.shape[1]
            bad, found = engine.detect(bad)
            if not found or not _same_place(found[0].box, box * scale):
                undetected += 1; continue                      # the gate already says "no face found" here
            f = found[0]
            al = engine.align(bad, f)
            X.append(quality_features(f, al))
            y.append(np.clip(cosine(clean, engine.embed(al)), 0, 1))
            photo.append(g)
            rule_ok.append(engine.quality(f, al, q).passed)
            other_ok.append(f.size >= q["min_face_px"] and abs(f.yaw) <= q["max_abs_yaw"])
        print(f"  photo {g + 1}: {person}, {photo.count(g)} usable copies")
    return {"X": np.array(X), "y": np.array(y), "photo": np.array(photo), "rule_ok": np.array(rule_ok, bool),
            "other_ok": np.array(other_ok, bool), "people": people, "skipped": skipped, "undetected": undetected,
            "n_files": len(items)}


def _same_place(a: np.ndarray, b: np.ndarray) -> bool:
    """Is the centre of box a inside box b? (guards against a false detection elsewhere in the picture)"""
    cx, cy = a[0] + a[2] / 2, a[1] + a[3] / 2
    return bool(b[0] <= cx <= b[0] + b[2] and b[1] <= cy <= b[1] + b[3])


# ---------- training and testing ----------
def train_one(X, y, photo, seed: int) -> tuple[QualityNet, dict]:
    """Early stopping needs data the weights never see: about 20% of the PHOTOS (at least one)."""
    rng = np.random.default_rng(seed)
    ids = rng.permutation(np.unique(photo))
    val = np.isin(photo, ids[:max(1, round(0.2 * len(ids)))])
    net = QualityNet(seed)
    return net, net.fit(X[~val], y[~val], X[val], y[val], seed=seed)


def cross_validate(d: dict, groups: np.ndarray, folds: int, seed: int) -> np.ndarray:
    """Every copy is scored by a network that never saw any copy from the same group."""
    ids = np.random.default_rng(seed).permutation(np.unique(groups))
    pred = np.full(len(d["y"]), np.nan)
    for k, test_ids in enumerate(np.array_split(ids, min(folds, len(ids)))):
        test = np.isin(groups, test_ids)
        net, _ = train_one(d["X"][~test], d["y"][~test], d["photo"][~test], seed + k)
        pred[test] = net.predict(d["X"][test])
    return pred


def compare(accepted: np.ndarray, good: np.ndarray) -> dict:
    """Bad let through = share of BAD copies accepted. Good rejected = share of GOOD copies refused."""
    bad = ~good
    return {"accuracy": float((accepted == good).mean()),
            "bad_let_through": float(accepted[bad].mean()) if bad.any() else None,
            "good_rejected": float((~accepted[good]).mean()) if good.any() else None}


def main() -> None:
    ap = argparse.ArgumentParser(description="Train the photo-quality network.")
    ap.add_argument("--photos", default=str(ROOT / "sample_faces"))
    ap.add_argument("--copies", type=int, default=300)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(ROOT / "models" / "quality_net.npz"))
    args = ap.parse_args()

    cfg = load_config()
    cfg["quality"]["use_learned"] = False               # the comparison needs the original rules
    min_score = cfg["quality"]["learned_min_score"]
    print(f"Making {args.copies} damaged copies of each photo in {args.photos} (in memory only)...")
    d = build_dataset(FaceEngine(cfg), cfg, args.photos, args.copies, args.seed)
    for name, why in d["skipped"]:
        print(f"  skipped {name}: {why}")
    n_photos, n_people = len(d["people"]), len(set(d["people"]))
    if n_photos < MIN_PHOTOS:
        sys.exit(f"\nOnly {n_photos} usable clean photo(s) out of {d['n_files']} file(s). At least {MIN_PHOTOS} are needed. "
                 "Put consented photos in sample_faces/ (anna_1.jpg, ben_1.jpg, ...). Nothing was trained or saved.")

    good = d["y"] >= min_score
    person_of = np.array([sorted(set(d["people"])).index(p) for p in d["people"]])[d["photo"]]
    tests = {"unseen photos": d["photo"]}
    if n_people >= 3:
        tests["unseen people"] = person_of              # stricter: other photos of the person are held out too
    report = {"photos": n_photos, "people": n_people, "copies_scored": len(good), "copies_no_face": d["undetected"],
              "good_share": float(good.mean()), "min_score": min_score, "seed": args.seed,
              "rules": compare(d["rule_ok"], good), "network": {}}
    for name, groups in tests.items():
        pred = cross_validate(d, groups, args.folds, args.seed)
        report["network"][name] = {**compare(d["other_ok"] & (pred >= min_score), good),
                                   "mean_abs_error": float(np.abs(pred - d["y"]).mean())}

    pct = lambda v: "n/a" if v is None else f"{v:.1%}"
    print(f"\nData: {n_photos} clean photos of {n_people} people -> {len(good)} damaged copies scored, "
          f"{d['undetected']} more where no face was found.")
    print(f"A copy is GOOD if its similarity to the clean photo is >= {min_score}. Good copies: {good.mean():.1%}.")
    print(f"\n{'method':34}{'accuracy':>10}{'bad let through':>18}{'good rejected':>16}")
    for name, r in [("accept everything (reference)", compare(np.ones(len(good), bool), good)),
                    ("hand-set rules", report["rules"]),
                    *[(f"network, {k}", v) for k, v in report["network"].items()]]:
        print(f"{name:34}{pct(r['accuracy']):>10}{pct(r['bad_let_through']):>18}{pct(r['good_rejected']):>16}")
    print("\nCopies of one photo are very alike, so the real sample size is the number of PHOTOS, not copies.\n"
          "The damage is artificial; this does not measure accuracy on real bad webcam photos.")

    net, hist = train_one(d["X"], d["y"], d["photo"], args.seed)
    net.save(args.out)
    report["final_epochs"] = hist["best_epoch"] + 1
    Path(args.out).with_suffix(".json").write_text(json.dumps(report, indent=2))
    print(f"\nSaved {args.out} (weights) and the measured numbers next to it as .json. No images were saved.")


if __name__ == "__main__":
    main()
