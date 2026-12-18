"""
gestures.py - turn 21 MediaPipe hand landmarks into a gesture name.

Version 1 uses simple geometric RULES (no training needed), so the prototype
can run before the dataset is recorded. In Experiment 1 these rules are
replaced by the best trained classifier; the rest of the program stays the same.

Landmark numbers (MediaPipe): 0 wrist; thumb 1-4; index 5-8; middle 9-12;
ring 13-16; little 17-20. Tips = 4, 8, 12, 16, 20.
"""
import numpy as np

WRIST, THUMB_TIP, INDEX_MCP, MIDDLE_MCP = 0, 4, 5, 9
TIPS = [8, 12, 16, 20]          # index, middle, ring, little fingertips
PIPS = [6, 10, 14, 18]          # the middle joint of each of those fingers

GESTURES = ["neutral", "pinch", "fist", "open", "point", "L", "two", "telephone"]


def hand_size(P):
    """Wrist to middle-finger knuckle distance: grows when the hand is nearer the camera."""
    return float(np.linalg.norm(P[MIDDLE_MCP, :2] - P[WRIST, :2])) + 1e-9


def finger_states(P):
    """True/False for index, middle, ring, little: is the finger straight?"""
    w = P[WRIST, :2]
    return [bool(np.linalg.norm(P[t, :2] - w) > 1.15 * np.linalg.norm(P[p, :2] - w))
            for t, p in zip(TIPS, PIPS)]


def thumb_out(P, threshold=0.75):
    return bool(np.linalg.norm(P[THUMB_TIP, :2] - P[INDEX_MCP, :2]) / hand_size(P) > threshold)


def index_reach(P):
    """Index tip to wrist / index knuckle to wrist: about 1 when the index is curled into a fist."""
    return float(np.linalg.norm(P[8, :2] - P[0, :2]) / (np.linalg.norm(P[INDEX_MCP, :2] - P[0, :2]) + 1e-9))

PINCH_ON, PINCH_OFF = 0.35, 0.50     # hysteresis: start below 0.35, end only above 0.50


def palm_size_3d(P):
    """Hand size in 3D (largest of three palm bones). Unlike the 2D size it does not
    shrink when the hand tilts, so the pinch ratio stays reliable."""
    return max(float(np.linalg.norm(P[a] - P[b])) for a, b in ((0, 5), (0, 9), (5, 17))) + 1e-9


def pinch_ratio(P):
    """3D distance between thumb tip and index tip, divided by the 3D palm size."""
    return float(np.linalg.norm(P[THUMB_TIP] - P[8]) / palm_size_3d(P))

def palm_width_ratio(P):
    """Palm width / palm length in the picture: small when the palm stands vertical (edge to the camera)."""
    return float(np.linalg.norm(P[5, :2] - P[17, :2]) / (np.linalg.norm(P[0, :2] - P[9, :2]) + 1e-9))

def scissor_gap(P):
    """Index tip to middle tip / 3D palm size: small = scissors closed, large = open."""
    return float(np.linalg.norm(P[8] - P[12]) / palm_size_3d(P))

def classify(P, was_pinching=False, prev=None):
    """
    P: (21, 3) landmarks in image coordinates (x, y in 0..1).
    Pinch uses two thresholds (hysteresis) so it does not flicker:
    it starts below PINCH_ON and only ends above PINCH_OFF.
    A fist is never a pinch (in a fist the thumb lies on the curled index finger).
    The thumb test for L / telephone also has hysteresis (easier to stay than to enter).
    """
    idx, mid, ring, little = finger_states(P)
    n = idx + mid + ring + little
    fist_like = not (mid or ring or little) and index_reach(P) < 1.25
    r = pinch_ratio(P)
    if r < (PINCH_OFF if was_pinching else PINCH_ON) and not fist_like:
        return "pinch"
    t_out = thumb_out(P, 0.70 if prev in ("L", "telephone") else 0.85)
    if n == 0:
        return "fist"
    if n == 4:
        return "blade" if palm_width_ratio(P) < 0.45 else "open"
    if idx and not (mid or ring or little):
        return "L" if t_out else "point"
    if idx and mid and not (ring or little):
        return "two"
    if little and not (idx or mid or ring) and t_out:
        return "telephone"
    return "neutral"


class StableGesture:
    """
    A gesture only becomes active after it is seen `frames` times in a row.
    Pinch starts at once (its distance hysteresis already stops flicker),
    so a quick pinch is not missed.
    """

    def __init__(self, frames=2):
        self.frames, self.current, self.candidate, self.count = frames, "neutral", None, 0

    def update(self, g):
        if g == "pinch" and self.current != "pinch":
            self.current, self.candidate, self.count = g, None, 0
        elif g == self.current:
            self.candidate, self.count = None, 0
        elif g == self.candidate:
            self.count += 1
            if self.count >= self.frames:
                self.current, self.candidate, self.count = g, None, 0
        else:
            self.candidate, self.count = g, 1
        return self.current


class Smoother:
    """Exponential moving average to reduce hand-tracking jitter."""

    def __init__(self, alpha=0.5):
        self.alpha, self.value = alpha, None

    def update(self, x):
        x = np.asarray(x, float)
        self.value = x if self.value is None else self.alpha * x + (1 - self.alpha) * self.value
        return self.value

    def reset(self):
        self.value = None
