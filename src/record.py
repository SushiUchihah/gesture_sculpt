"""
record.py - record labelled hand landmarks for Experiment 1 (one session per run).

Run:   python src/record.py --no-flip --session 1
Keys:  1-8   choose the gesture (see the list on screen)
       SPACE start / pause recording (stops by itself at --target frames)
       Q     quit (everything is already saved)

Show ONE hand at a time. While recording, move the hand a little: left/right, nearer/further,
slightly tilted, so the data contains natural variation.
Suggested hands: pinch, scissors (two), telephone -> right hand; L, blade -> left hand;
open, fist, neutral -> half with each hand.
Saved to data/gestures_session<N>.csv: session, time, label, side, then x0 y0 z0 ... x20 y20 z20.
"""
import argparse, csv, os, time
import cv2
import numpy as np
from hands import HandTracker, draw, open_camera
from stability import HandStabilizer
from features import CLASSES

ap = argparse.ArgumentParser()
ap.add_argument("--cam", default="http://127.0.0.1:4747/video")
ap.add_argument("--rotate", type=int, default=0, choices=[0, 90, 180, 270])
ap.add_argument("--no-flip", action="store_true")
ap.add_argument("--view", default="top", choices=["top", "front"])
ap.add_argument("--session", type=int, required=True)
ap.add_argument("--target", type=int, default=300, help="frames per gesture in this session")
args = ap.parse_args()

os.makedirs("data", exist_ok=True)
path = os.path.join("data", f"gestures_session{args.session}.csv")
counts = {c: 0 for c in CLASSES}
if os.path.exists(path):
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            counts[row["label"]] = counts.get(row["label"], 0) + 1
new_file = not os.path.exists(path)
out = open(path, "a", newline="")
w = csv.writer(out)
if new_file:
    w.writerow(["session", "t", "label", "side"] + [f"{c}{i}" for i in range(21) for c in "xyz"])

cap = open_camera(args.cam)
tracker = HandTracker()
stab = HandStabilizer(mirrored=not args.no_flip, view=args.view)
rot = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}
label, recording, t0 = CLASSES[0], False, time.perf_counter()
WIN = "Record gestures (1-8 choose, SPACE record, Q quit)"
while True:
    ok, frame = cap.read()
    if not ok:
        print("No frame from the camera."); break
    if args.rotate:
        frame = cv2.rotate(frame, rot[args.rotate])
    if not args.no_flip:
        frame = cv2.flip(frame, 1)
    t = time.perf_counter() - t0
    hands = stab.update(tracker.track(frame), t)
    live = {s: P for s, (P, held) in hands.items() if not held}
    msg = ""
    if len(live) == 1:
        side, P = next(iter(live.items()))
        draw(frame, {"P": P}, side, (0, 220, 0) if side == "Right" else (255, 160, 0))
        if recording:
            w.writerow([args.session, round(t, 3), label, side] + [round(float(v), 5) for v in P.ravel()])
            counts[label] += 1
            if counts[label] >= args.target:
                recording = False
                msg = f"{label}: {args.target} frames done"
    elif len(live) == 2:
        msg = "show ONE hand only"
    else:
        msg = "no hand"
    y = 26
    head = f"session {args.session}   gesture: {label}   {'RECORDING' if recording else 'paused'}   {msg}"
    cv2.putText(frame, head, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255) if recording else (0, 255, 255), 2)
    for k, c in enumerate(CLASSES):
        y += 22
        cv2.putText(frame, f"{k + 1} {c:10s} {counts[c]:4d}/{args.target}", (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (255, 255, 255) if c != label else (0, 255, 255), 1)
    cv2.imshow(WIN, frame)
    key = cv2.waitKey(1) & 0xFF
    if key in (ord("q"), 27):
        break
    if ord("1") <= key <= ord(str(len(CLASSES))):
        label, recording = CLASSES[key - ord("1")], False
    elif key == ord(" "):
        recording = not recording and counts[label] < args.target
out.close()
cap.release()
cv2.destroyAllWindows()
print(f"saved to {path}: " + ", ".join(f"{c} {n}" for c, n in counts.items()))