"""
check_camera.py - STEP 1: test the phone camera, hand tracking and gesture rules.

Run:  python src/check_camera.py            (camera 0)
      python src/check_camera.py --cam 1    (if 0 is the laptop webcam)
Shows the video with the 21 points on each hand, the hand's side (Left/Right)
and the gesture name. Press Q to quit.
"""
import argparse, time
import cv2
from hands import HandTracker, draw, open_camera
from gestures import classify, StableGesture

ap = argparse.ArgumentParser()
ap.add_argument("--cam", default="0", help="camera number, or a link like http://192.168.1.5:4747/video")
ap.add_argument("--rotate", type=int, default=0, choices=[0, 90, 180, 270], help="turn the camera picture")
ap.add_argument("--no-flip", action="store_true", help="do not mirror the image (camera above the hands)")
args = ap.parse_args()

cap = open_camera(args.cam)
tracker = HandTracker()
stable = {"Left": StableGesture(), "Right": StableGesture()}
fps, last = 0.0, time.perf_counter()
while True:
    ok, frame = cap.read()
    if not ok:
        print("No frame from the camera."); break
    if args.rotate:
        frame = cv2.rotate(frame, {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}[args.rotate])
    if not args.no_flip:
        frame = cv2.flip(frame, 1)                   # mirror, like looking in a mirror
    t0 = time.perf_counter()
    hands = tracker.track(frame)
    track_ms = (time.perf_counter() - t0) * 1000
    for hd in hands:
        s = stable[hd["label"]]
        g = s.update(classify(hd["P"], s.current == "pinch"))
        draw(frame, hd, f'{hd["label"]}: {g}', (0, 220, 0) if hd["label"] == "Right" else (255, 160, 0))
    now = time.perf_counter()
    fps = 0.9 * fps + 0.1 / max(now - last, 1e-6); last = now
    cv2.putText(frame, f"FPS {fps:4.1f}  tracking {track_ms:4.1f} ms  hands {len(hands)}",
                (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    cv2.imshow("Camera check (Q to quit)", frame)
    if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
        break
cap.release()
cv2.destroyAllWindows()
