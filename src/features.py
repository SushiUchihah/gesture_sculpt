"""
features.py - the numbers a gesture classifier sees (used by record.py, train_exp1.py and the app).

From the 21 MediaPipe landmarks of one hand:
  * 63 coordinates: relative to the wrist, divided by the 3D palm size (so the same gesture gives
    the same numbers anywhere in the picture and at any distance);
  * 5 fingertip-to-wrist distances, 10 fingertip-to-fingertip distances;
  * 15 finger-bend angles (3 joints per finger).
A LEFT hand is mirrored first, so one classifier works for both hands.
"""
import numpy as np

ASPECT = 480 / 640          # image height / width: MediaPipe x and y are scaled differently
TIPS = [4, 8, 12, 16, 20]
FINGERS = [(1, 2, 3, 4), (5, 6, 7, 8), (9, 10, 11, 12), (13, 14, 15, 16), (17, 18, 19, 20)]
CLASSES = ["neutral", "open", "pinch", "fist", "L", "two", "telephone", "blade"]


def normalize(P, side):
    Q = np.asarray(P, float).copy()
    Q[:, 1] *= ASPECT                       # make x and y the same unit
    Q -= Q[0]                               # wrist = (0, 0, 0)
    if side == "Left":
        Q[:, 0] = -Q[:, 0]                  # mirror: a left hand looks like a right hand
    th = np.arctan2(Q[9, 0], -Q[9, 1])      # turn the hand upright: wrist -> middle knuckle points straight up
    c, s = np.cos(th), np.sin(th)
    x, y = Q[:, 0].copy(), Q[:, 1].copy()
    Q[:, 0], Q[:, 1] = c * x + s * y, -s * x + c * y
    size = max(np.linalg.norm(Q[a] - Q[b]) for a, b in ((0, 5), (0, 9), (5, 17))) + 1e-9
    return Q / size


def _angle(a, b, c):
    v1, v2 = a - b, c - b
    cos = (v1 @ v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-9)
    return float(np.arccos(np.clip(cos, -1.0, 1.0)))


def features(P, side):
    Q = normalize(P, side)
    tip_wrist = [np.linalg.norm(Q[t]) for t in TIPS]
    tip_tip = [np.linalg.norm(Q[a] - Q[b]) for i, a in enumerate(TIPS) for b in TIPS[i + 1:]]
    angles = []
    for f in FINGERS:
        chain = [0] + list(f)
        for j in range(1, 4):
            angles.append(_angle(Q[chain[j - 1]], Q[chain[j]], Q[chain[j + 1]]))
    return np.concatenate([Q.ravel(), tip_wrist, tip_tip, angles])


FEATURE_NAMES = ([f"{c}{i}" for i in range(21) for c in "xyz"] + [f"tipwrist_{t}" for t in TIPS] +
                 [f"tip{a}_{b}" for i, a in enumerate(TIPS) for b in TIPS[i + 1:]] +
                 [f"angle_f{k}_j{j}" for k in range(5) for j in range(3)])