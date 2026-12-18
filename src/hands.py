"""
hands.py - hand tracking with MediaPipe Hands.

Works with both MediaPipe interfaces:
  * the classic one (mp.solutions.hands), if your version still has it;
  * the newer Tasks API (HandLandmarker), which needs the model file
    hand_landmarker.task in the project folder.
track(frame_bgr) returns a list of hands: {"label": "Left"/"Right", "P": (21, 3) array},
with x, y in 0..1 of the image (0, 0 = top left).
"""
import os, time, threading
import cv2
import numpy as np
import mediapipe as mp

MODEL = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "hand_landmarker.task")
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
             "hand_landmarker/float16/latest/hand_landmarker.task")

CONNECTIONS = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11),
               (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)]


class HandTracker:
    def __init__(self, max_hands=2):
        self.mode = None
        if hasattr(mp, "solutions") and hasattr(mp.solutions, "hands"):
            self.mode = "solutions"
            self.hands = mp.solutions.hands.Hands(
                max_num_hands=max_hands, model_complexity=0,
                min_detection_confidence=0.6, min_tracking_confidence=0.3)
        else:
            if not os.path.exists(MODEL):
                raise SystemExit(
                    "\nMediaPipe needs the model file 'hand_landmarker.task'.\n"
                    f"Download it from:\n  {MODEL_URL}\nand put it here:\n  {MODEL}\n")
            from mediapipe.tasks import python as mpt
            from mediapipe.tasks.python import vision
            self.mode = "tasks"
            opts = vision.HandLandmarkerOptions(
                base_options=mpt.BaseOptions(model_asset_path=MODEL),
                running_mode=vision.RunningMode.VIDEO, num_hands=max_hands,
                min_hand_detection_confidence=0.6, min_hand_presence_confidence=0.3,
                min_tracking_confidence=0.3)
            self.hands = vision.HandLandmarker.create_from_options(opts)
            self.t0 = time.perf_counter()
            self.last_ms = -1
        print(f"[hands] MediaPipe {mp.__version__}, using the '{self.mode}' interface")

    def track(self, frame_bgr):
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        out = []
        if self.mode == "solutions":
            res = self.hands.process(rgb)
            if res.multi_hand_landmarks:
                for lms, hd in zip(res.multi_hand_landmarks, res.multi_handedness):
                    P = np.array([[p.x, p.y, p.z] for p in lms.landmark])
                    out.append({"label": hd.classification[0].label, "P": P})
        else:
            ms = int((time.perf_counter() - self.t0) * 1000)
            ms = max(ms, self.last_ms + 1)            # timestamps must always increase
            self.last_ms = ms
            img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
            res = self.hands.detect_for_video(img, ms)
            for lms, hd in zip(res.hand_landmarks, res.handedness):
                P = np.array([[p.x, p.y, p.z] for p in lms])
                out.append({"label": hd[0].category_name, "P": P})
        return out


def draw(frame, hand, text=None, colour=(0, 220, 0)):
    h, w = frame.shape[:2]
    pts = (hand["P"][:, :2] * [w, h]).astype(int)
    for a, b in CONNECTIONS:
        cv2.line(frame, tuple(pts[a]), tuple(pts[b]), colour, 2)
    for p in pts:
        cv2.circle(frame, tuple(p), 3, (255, 255, 255), -1)
    if text:
        cv2.putText(frame, text, (pts[0][0] - 40, pts[0][1] + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, colour, 2)


def open_camera(index):
    """
    index: a camera number ("0", "1") or a video link such as
    "http://192.168.1.5:4747/video" (the DroidCam phone app over Wi-Fi).
    Camera numbers: try the camera methods one by one (some OpenCV builds cannot use every one).
    """
    index = str(index)
    if not index.isdigit():
        cap = cv2.VideoCapture(index)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        ok = cap.isOpened() and cap.read()[0]
        if ok:
            print(f"[camera] opened video link {index}")
            return LatestFrame(cap)
        raise SystemExit(f"Could not open {index}.\n"
                         "  * Wait 5 seconds and try again (the phone may still be busy with the last session).\n"
                         "  * Or close and reopen the DroidCam app on the phone, then run the adb forward command again.\n"
                         "  * DroidCam Client on the laptop must be closed.")
    index = int(index)
    names = ["CAP_MSMF", "CAP_DSHOW", "CAP_ANY"] if os.name == "nt" else ["CAP_ANY"]
    for name in names:
        backend = getattr(cv2, name, None)
        if backend is None:
            continue
        cap = cv2.VideoCapture(index, backend)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)        # keep at most 1 old frame
            ok, _ = cap.read()
            if ok:
                print(f"[camera] camera {index} opened with {name}")
                return LatestFrame(cap)
        cap.release()
    raise SystemExit(f"Camera {index} did not open. Try another number (--cam 0, 1, 2) "
                     "and check that DroidCam Client is started.")


class LatestFrame:
    """
    Reads the camera in a background thread and keeps ONLY the newest frame.
    Without this, video links buffer old frames and the hand drawing lags behind
    the real hand. read() waits for a frame newer than the last one returned.
    """

    def __init__(self, cap):
        self.cap, self.frame, self.ok, self.id, self.taken, self.t = cap, None, True, 0, 0, 0.0
        self.cond = threading.Condition()
        self.running = True
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def _loop(self):
        while self.running:
            ok, f = self.cap.read()
            t = time.perf_counter()
            with self.cond:
                self.ok, self.frame, self.t = ok, f, t
                self.id += 1
                self.cond.notify_all()
            if not ok:
                break

    def read(self):
        ok, f, _ = self.read_timed()
        return ok, f

    def read_timed(self):
        """Like read(), plus the time the frame arrived (for latency logging)."""
        with self.cond:
            self.cond.wait_for(lambda: self.id > self.taken or not self.ok, timeout=2.0)
            if self.id == self.taken:          # nothing new within 2 s
                return False, None, 0.0
            self.taken = self.id
            return self.ok, self.frame, self.t

    def release(self):
        self.running = False
        self.thread.join(timeout=1.0)
        self.cap.release()
