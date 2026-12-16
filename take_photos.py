"""Take consented face photos for training and evaluation, saved to sample_faces/ only if suitable.

Run:   python take_photos.py --person ashray
Keys (click the video window first):   SPACE = take a photo    U = undo (delete) the last one    Q = quit

This is the ONLY script that saves face photos. Use it only with people who agreed, and delete the photos
after the project. The voting app itself never saves any.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import cv2

from neuralvote.pipeline import load_config
from neuralvote.vision import FaceEngine
from record_liveness import need_window_support, put

OUT = Path(__file__).resolve().parent / "sample_faces"
WINDOW = "NeuralVote - take photos"
GOAL = 8
TIPS = ["look straight, normal face", "small smile", "sit a little closer", "sit a little further away",
        "change the light (lamp or window)", "turn your head very slightly left", "very slightly right",
        "glasses on/off, or another background"]


def check_photo(engine, cfg, frame):
    """Same checks as the gate and the trainer. Returns (problem or None, quality or None, faces, picture)."""
    small, faces = engine.detect(frame)
    if not faces:
        return "no face found", None, faces, small
    ratio = cfg["detector"].get("multi_face_ratio", 0.6)
    if len(faces) > 1 and faces[1].size > ratio * faces[0].size:
        return "more than one face", None, faces, small
    q = engine.quality(faces[0], engine.align(small, faces[0]), cfg["quality"])
    return ("; ".join(q.reasons) or None), q, faces, small


def next_path(folder: Path, person: str) -> Path:
    """First free name: ashray_1.jpg, ashray_2.jpg, ... (never overwrites)"""
    n = 1
    while any(folder.glob(f"{person}_{n}.*")):
        n += 1
    return folder / f"{person}_{n}.jpg"


def main() -> None:
    ap = argparse.ArgumentParser(description="Take consented photos for sample_faces/.")
    ap.add_argument("--person", required=True, help="first name, e.g. ashray (always use the same spelling)")
    ap.add_argument("--camera", type=int, default=0, help="try 1 if 0 opens the wrong camera")
    args = ap.parse_args()
    person = re.sub(r"[^a-z0-9]+", "", args.person.lower())
    if not person:
        sys.exit("--person needs at least one letter or digit.")

    need_window_support()
    cfg = load_config()
    cfg["quality"]["use_learned"] = False           # always judge by the hand-set rules
    engine = FaceEngine(cfg)
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened() or not cap.read()[0]:
        sys.exit("Could not open the webcam. On a Mac: System Settings > Privacy & Security > Camera, allow the app "
                 "you run this from (Terminal or Visual Studio Code), then quit and reopen it. Also close other "
                 "programs that use the camera.")

    OUT.mkdir(exist_ok=True)
    saved: list[Path] = []
    message, failures = "Press SPACE to take a photo", 0
    cv2.namedWindow(WINDOW)
    while True:
        ok, frame = cap.read()
        if not ok:
            failures += 1
            if failures > 30:
                print("The webcam stopped sending pictures.")
                break
            continue
        failures = 0
        problem, q, faces, small = check_photo(engine, cfg, frame)

        view = small.copy()
        if faces:
            x, y, w, h = faces[0].box.astype(int)
            cv2.rectangle(view, (x, y), (x + w, y + h), (80, 160, 255) if problem else (80, 200, 80), 2)
        view = cv2.flip(view, 1)                    # mirror only what is shown; the saved photo is not mirrored
        put(view, f"{person}: {len(saved)} of {GOAL} photos", 32)
        put(view, f"Not suitable: {problem}" if problem else "Suitable - press SPACE", 62,
            (80, 160, 255) if problem else (80, 220, 80), 0.6)
        if q:
            put(view, f"sharpness {q.sharpness:.0f}  brightness {q.brightness:.0f}  face {q.face_px:.0f}px  "
                      f"head-turn {q.yaw:+.2f}", 90, scale=0.55)
        put(view, message, 120, (0, 220, 255), 0.6)
        put(view, "SPACE take photo   U undo   Q quit", view.shape[0] - 16, scale=0.55)
        cv2.imshow(WINDOW, view)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), ord("Q"), 27):
            break
        if key == ord(" "):
            if problem:
                message = "NOT saved - see the reason above"
                print(f"not saved: {problem}")
                continue
            path = next_path(OUT, person)
            if not cv2.imwrite(str(path), frame, [cv2.IMWRITE_JPEG_QUALITY, 95]):
                sys.exit(f"Could not write {path}")
            saved.append(path)
            message = "Saved. " + (f"Next: {TIPS[len(saved) % len(TIPS)]}" if len(saved) < GOAL else "Enough - press Q")
            print(f"saved {path.name}: sharpness {q.sharpness:.0f}, brightness {q.brightness:.0f}, "
                  f"face {q.face_px:.0f}px, head-turn {q.yaw:+.2f}")
        elif key in (ord("u"), ord("U")) and saved:
            path = saved.pop()
            path.unlink(missing_ok=True)
            message = f"Deleted {path.name}"
            print(message)

    cap.release()
    cv2.destroyAllWindows()
    print(f"{len(saved)} new photo(s) of {person} in {OUT}")


if __name__ == "__main__":
    main()
