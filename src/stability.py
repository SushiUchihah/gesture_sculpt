"""
stability.py - steady LEFT and RIGHT hand tracks.

Which hand is which (MediaPipe's own Left/Right label is unreliable, especially with
a non-mirrored camera or when it sees the back of the hand):
  1. Two hands visible: the one further LEFT in the picture is the left hand. This is
     the most reliable rule, and it also teaches us whether MediaPipe's labels are
     swapped for this camera set-up (learned automatically, see swap_score).
  2. One hand that was already being tracked: it keeps its side (continuity).
  3. A new single hand: near the left/right edge -> that side; in the middle ->
     MediaPipe's label, corrected by what was learned in rule 1.
Then: One Euro filter on all 21 landmarks, and the last pose is held for HOLD_FRAMES
frames after a short loss (marked "held").
"""
import numpy as np
from filters import OneEuro

HOLD_FRAMES = 6          # about 0.2 s at 30 fps
MATCH_DIST = 0.20        # max wrist jump between frames (fraction of image width)
EDGE = 0.35              # a single new hand left of 0.35 / right of 0.65 -> that side
SIDES = ("Left", "Right")
MEMORY_S = 10.0          # a hand's last position is remembered for 10 s
MEMORY_NEAR = 0.30       # a lone hand this close to a remembered position is that hand
CHIRAL_MIN = 0.35        # thumb-side rule only used when the hand is flat enough to the camera
CHIRAL_STRONG = 0.50     # a new hand this clearly flat: its thumb side beats the position memory
CORRECT_FRAMES = 15      # a tracked hand showing the other side's thumb side for 0.5 s is moved over


def _other(side):
    return "Right" if side == "Left" else "Left"


class HandStabilizer:
    def __init__(self, mirrored, view="top", min_cutoff=1.2, beta=1.0):
        """mirrored: True if the picture is mirrored like a selfie (MediaPipe's labels are
        correct then); False for a normal, non-mirrored picture (labels usually swapped)."""
        self.swap_score = 0.0 if mirrored else 1.0    # 0 = labels correct, 1 = labels swapped
        self.tracks = {s: {"P": None, "missing": 0, "filter": OneEuro(min_cutoff, beta)} for s in SIDES}
        self.last_seen = {}                            # side -> (wrist x/y, time)
        # thumb-side rule: camera looking DOWN sees the back of the hand ("top"); facing you sees the palm ("front")
        self.chiral_sign = (-1 if mirrored else 1) * (1 if view == "top" else -1)
        self.chiral_flip = 0.0                         # learned: 1 = the thumb rule is the other way round here
        self.wrong = {s: 0 for s in SIDES}
        self.t = 0.0

    def swap(self):
        """Manual fix (key H): exchange the left and right hand."""
        L, R = self.tracks["Left"], self.tracks["Right"]
        self.tracks["Left"], self.tracks["Right"] = R, L
        self.last_seen = {_other(s): v for s, v in self.last_seen.items()}

    def labels_swapped(self):
        return self.swap_score > 0.5
    def chirality_side(self, P, threshold=None):
        """Left/right from which side the thumb is on (index knuckle vs little-finger knuckle around the
        wrist). Seen from the back with a normal picture: thumb left = right hand. None if the hand is
        too much on its edge to tell."""
        a, b = P[5, :2] - P[0, :2], P[17, :2] - P[0, :2]
        c = a[0] * b[1] - a[1] * b[0]
        if abs(c) < (threshold or CHIRAL_MIN) * np.linalg.norm(a) * np.linalg.norm(b):
            return None
        sign = -self.chiral_sign if self.chiral_flip > 0.5 else self.chiral_sign
        return "Right" if c * sign > 0 else "Left"

    def thumb_rule_flipped(self):
        return self.chiral_flip > 0.5

    def _cross(self, P):
        a, b = P[5, :2] - P[0, :2], P[17, :2] - P[0, :2]
        return a[0] * b[1] - a[1] * b[0]

    def _move_track(self, src, dst):
        self.tracks[dst] = self.tracks[src]
        self.tracks[src] = {"P": None, "missing": 0, "filter": OneEuro(self.tracks[dst]["filter"].min_cutoff,
                                                                      self.tracks[dst]["filter"].beta)}
        if src in self.last_seen:
            self.last_seen[dst] = self.last_seen.pop(src)

    def _label_side(self, d):
        return _other(d["label"]) if self.labels_swapped() else d["label"]

    def _assign(self, dets):
        """Return {side: P} for this frame."""
        if len(dets) >= 2:
            a, b = sorted(dets[:2], key=lambda d: d["P"][0, 0])        # by wrist x
            # learn whether MediaPipe's labels are swapped for this camera
            if a["label"] == "Left" and b["label"] == "Right":
                self.swap_score = max(0.0, self.swap_score - 0.1)
            elif a["label"] == "Right" and b["label"] == "Left":
                self.swap_score = min(1.0, self.swap_score + 0.1)
            # learn whether the thumb rule is the right way round for this camera (left hand = left in picture)
            ca, cb = self._cross(a["P"]) * self.chiral_sign, self._cross(b["P"]) * self.chiral_sign
            if ca < 0 < cb:
                self.chiral_flip = max(0.0, self.chiral_flip - 0.1)
            elif cb < 0 < ca:
                self.chiral_flip = min(1.0, self.chiral_flip + 0.1)
            return {"Left": a["P"], "Right": b["P"]}
        if not dets:
            return {}
        P = dets[0]["P"]
        # continuity: the nearest existing track keeps the hand
        best, best_d = None, MATCH_DIST
        for s, tr in self.tracks.items():
            if tr["P"] is not None:
                dist = float(np.linalg.norm(P[0, :2] - tr["P"][0, :2]))
                if dist < best_d:
                    best, best_d = s, dist
        if best is not None:
            return {best: P}                           # a tracked hand keeps its side, even when turned palm-up
        # a new lone hand: first where each hand was last seen, then the thumb side, then MediaPipe's label
        mem = {s: p for s, (p, ts) in self.last_seen.items() if self.t - ts < MEMORY_S}
        w = P[0, :2]
        mem_side = None
        if len(mem) == 2:
            mem_side = min(mem, key=lambda s: np.linalg.norm(w - mem[s]))
        elif len(mem) == 1:
            s, p = next(iter(mem.items()))
            mem_side = s if np.linalg.norm(w - p) < MEMORY_NEAR else None
        cs = self.chirality_side(P)
        strong = self.chirality_side(P, CHIRAL_STRONG)          # clearly flat hand, clear thumb side
        if strong is not None and strong != mem_side:
            return {strong: P}
        if mem_side is not None:
            return {mem_side: P}
        if cs is not None:
            return {cs: P}
        return {self._label_side(dets[0]): P}
    def update(self, detections, t):
        """detections: list of {"label", "P"}. Returns {side: (P, held)}."""
        self.t = t
        assigned = self._assign(detections)
        out = {}
        for s, tr in self.tracks.items():
            if s in assigned:
                P = assigned[s]
                if tr["P"] is not None and np.linalg.norm(P[0, :2] - tr["P"][0, :2]) > MATCH_DIST:
                    tr["filter"].reset()           # a different hand took this side: do not smooth across it
                tr["P"] = tr["filter"](P, t)
                tr["missing"] = 0
                self.last_seen[s] = (tr["P"][0, :2].copy(), t)
                out[s] = (tr["P"], False)
            elif tr["P"] is not None and tr["missing"] < HOLD_FRAMES:
                tr["missing"] += 1
                out[s] = (tr["P"], True)
            else:
                tr["P"] = None
                tr["filter"].reset()
        return out