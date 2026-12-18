"""
classifier.py - use the gesture classifier trained in Experiment 1 inside the app.

train_exp1.py saves results/gesture_model.joblib (the best classifier and feature set).
If that file exists the app uses it; otherwise the app keeps its simple geometric rules.
"""
import os
import joblib
from features import features

MODEL_PATH = os.path.join("results", "gesture_model.joblib")


class GestureModel:
    def __init__(self, path=MODEL_PATH):
        d = joblib.load(path)
        self.pipe, self.name, self.features = d["pipeline"], d["name"], d["feature_set"]

    @staticmethod
    def load_if_exists(path=MODEL_PATH):
        if os.path.exists(path):
            m = GestureModel(path)
            print(f"[classifier] using {m.name} ({m.features} features) from {path}")
            return m
        print("[classifier] no trained model yet - using the geometric rules")
        return None

    def predict(self, P, side):
        return str(self.pipe.predict(features(P, side)[None, :])[0])