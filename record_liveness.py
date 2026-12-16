"""Record 2-second liveness clips as NUMBERS ONLY (no video or photo is ever saved).

Run:   python record_liveness.py --person ashray
Keys (click the video window first):
  1 = real face    2 = printed photo    3 = photo on a phone
  SPACE = record one clip    U = undo (delete) the last clip    Q = quit

Each run is one "session". Record real AND spoof clips in every session: the models are later
tested on whole sessions they never saw, and both classes must appear under the same conditions.
"""
from __future__ import annotations

import argparse
import re
import sys
import time
from pathlib import Path

import cv2

from neuralvote.liveness_features import frame_features, write_clip
from neuralvote.pipeline import load_config
from neuralvote.vision import FaceEngine

OUT = Path(__file__).resolve().parent / "data" / "liveness"
N_FRAMES, FPS = 30, 15            # 30 frames at 15 per second = 2 seconds
MIN_FACES = 24                    # a clip needs a face in at least 24 of its 30 frames
MAX_SECONDS = 3.0                 # a camera slower than this gives an unusable clip
COUNTDOWN = 2.0
KINDS = {"1": ("real", "face"), "2": ("spoof", "print"), "3": ("spoof", "phone")}
WINDOW = "NeuralVote - liveness recorder"


def clip_problem(rows: list[dict]) -> str | None:
    """Why a finished clip should be thrown away, or None if it is fine."""
    found = sum(r["face_found"] for r in rows)
    if len(rows) < N_FRAMES:
        return f"camera too slow ({len(rows)}/{N_FRAMES} frames)"
    if found < MIN_FACES:
        return f"face seen in only {found}/{N_FRAMES} frames"
    return None


def need_window_support() -> None:
    """requirements.txt installs OpenCV without window support on Linux and Windows. The web app does not need it."""
    if any("GUI:" in line and "NONE" in line for line in cv2.getBuildInformation().splitlines()):
        sys.exit("This script opens a camera window, so it needs the full OpenCV package:\n"
                 "  pip uninstall opencv-python-headless\n  pip install opencv-python==5.1.0.95")


def put(img, text, y, color=(255, 255, 255), scale=0.7):
    cv2.putText(img, text, (16, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 5, cv2.LINE_AA)
    cv2.putText(img, text, (16, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2, cv2.LINE_AA)


def main() -> None:
    ap = argparse.ArgumentParser(description="Record liveness clips as numbers only.")
    ap.add_argument("--person", required=True, help="first name or initials of the person at the camera")
    ap.add_argument("--camera", type=int, default=0, help="try 1 if 0 opens the wrong camera")
    args = ap.parse_args()
    person = re.sub(r"[^a-z0-9]+", "", args.person.lower())
    if not person:
        sys.exit("--person needs at least one letter or digit.")

    need_window_support()
    engine = FaceEngine(load_config())
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened() or not cap.read()[0]:
        sys.exit("Could not open the webcam. On a Mac: System Settings > Privacy & Security > Camera, allow the app "
                 "you run this from (Terminal or Visual Studio Code), then quit and reopen it. Also close other "
                 "programs that use the camera.")

    session = f"{person}-{time.strftime('%Y%m%d-%H%M%S')}"
    label, kind = KINDS["1"]
    counts = {k: 0 for _, k in KINDS.values()}
    saved: list[tuple[Path, str]] = []
    clip_n, state, t0, rows = 0, "idle", 0.0, []
    message = "Press 1, 2 or 3, then SPACE"
    cv2.namedWindow(WINDOW)
    failures = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            failures += 1
            if failures > 30:
                print("The webcam stopped sending pictures.")
                break
            continue
        failures = 0
        small, faces = engine.detect(frame)
        now = time.perf_counter()

        if state == "countdown" and now - t0 >= COUNTDOWN:
            state, t0, rows = "recording", now, []
        if state == "recording":
            if now - t0 >= len(rows) / FPS:
                row = {"t": now - t0, "face_found": int(bool(faces))}
                if faces:
                    row.update(frame_features(faces[0], small.shape[1], small.shape[0]))
                rows.append(row)
            if len(rows) == N_FRAMES or now - t0 > MAX_SECONDS:
                state = "idle"
                problem = clip_problem(rows)
                if problem:
                    message = f"NOT saved: {problem}. Try again."
                else:
                    clip_n += 1
                    path = OUT / f"{label}_{kind}_{session}_{clip_n:02d}.csv"
                    write_clip(path, {"session": session, "person": person, "label": label,
                                      "kind": kind, "clip": clip_n}, rows)
                    saved.append((path, kind))
                    counts[kind] += 1
                    message = f"Saved clip {clip_n} ({kind})"
                print(message)

        view = small.copy()
        if faces:
            x, y, w, h = faces[0].box.astype(int)
            cv2.rectangle(view, (x, y), (x + w, y + h), (80, 200, 80), 2)
        view = cv2.flip(view, 1)          # mirror only what is shown; the numbers use the original frame
        put(view, f"Mode: {label.upper()} ({kind})", 32, (80, 220, 80) if label == "real" else (80, 160, 255))
        put(view, f"real {counts['face']}   print {counts['print']}   phone {counts['phone']}", 62)
        if state == "countdown":
            put(view, f"Get ready... {COUNTDOWN - (now - t0):.1f}", 100, (0, 220, 255), 1.0)
        elif state == "recording":
            put(view, f"RECORDING {len(rows)}/{N_FRAMES}", 100, (60, 60, 255), 1.0)
        else:
            put(view, message if faces else "No face found", 100, (0, 220, 255))
        put(view, "1 real  2 print  3 phone  SPACE record  U undo  Q quit", view.shape[0] - 16, scale=0.55)
        cv2.imshow(WINDOW, view)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), ord("Q"), 27):
            break
        if state != "idle" or key == 255:
            continue
        if chr(key) in KINDS:
            label, kind = KINDS[chr(key)]
            message = "Press SPACE to record"
        elif key == ord(" "):
            state, t0 = "countdown", now
        elif key in (ord("u"), ord("U")) and saved:
            path, k = saved.pop()
            path.unlink(missing_ok=True)
            counts[k] -= 1
            message = f"Deleted {path.name}"

    cap.release()
    cv2.destroyAllWindows()
    print(f"Session {session}: {counts['face']} real, {counts['print']} print, {counts['phone']} phone. Folder: {OUT}")


if __name__ == "__main__":
    main()
