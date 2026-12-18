"""
train_exp1.py - Experiment 1: 6 classifiers x (all features, Mutual Information features).

Run (after recording):  python src/train_exp1.py
Data:    data/gestures_session*.csv  (from record.py)
Split:   the LAST session is the test set; the earlier sessions are for training. Settings are
         tuned by cross-validation that keeps each session together (GroupKFold), because
         neighbouring frames are almost identical and a random split would look too good.
Outputs (results/):
  table5_exp1.csv          macro F1, accuracy, precision, recall, prediction time for all 12 configurations
  exp1_confusion.csv/.png  confusion matrix of the best configuration on the test session
  exp1_per_gesture.csv     F1 per gesture for the best configuration
  gesture_model.joblib     the best configuration (highest macro F1, then fastest) - used by the app
"""
import glob, os, time, warnings
from functools import partial
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import GridSearchCV, GroupKFold, StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from features import features, FEATURE_NAMES

warnings.filterwarnings("ignore")
SEED = 42
os.makedirs("results", exist_ok=True)

files = sorted(glob.glob(os.path.join("data", "gestures_session*.csv")))
if not files:
    raise SystemExit("No data yet. Record first:  python src/record.py --no-flip --session 1")
df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
coords = df[[f"{c}{i}" for i in range(21) for c in "xyz"]].to_numpy().reshape(-1, 21, 3)
X = np.array([features(P, s) for P, s in zip(coords, df["side"])])
y = df["label"].to_numpy()
sessions = df["session"].to_numpy()
order = sorted(set(sessions))
print(f"{len(df)} samples, {X.shape[1]} features, sessions {order}")
print(df.groupby(["session", "label"]).size().unstack(fill_value=0))

if len(order) >= 2:
    test_s = order[-1]
    tr, te = sessions != test_s, sessions == test_s
    Xtr, ytr, gtr, Xte, yte = X[tr], y[tr], sessions[tr], X[te], y[te]
    split_note = f"train sessions {order[:-1]}, test session {test_s}"
else:
    print("WARNING: only one session - using a random 70/30 split (pilot only, results too optimistic)")
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, stratify=y, random_state=SEED)
    gtr, split_note = None, "single session, random 70/30 split"
n_tr_sessions = len(set(gtr)) if gtr is not None else 0
cv = GroupKFold(n_splits=n_tr_sessions) if n_tr_sessions >= 2 else StratifiedKFold(5, shuffle=True, random_state=SEED)
fit_kw = {"groups": gtr} if n_tr_sessions >= 2 else {}
print("split:", split_note, "| tuning:", type(cv).__name__)

models = {
    "k-nearest neighbours": (KNeighborsClassifier(), {"clf__n_neighbors": [3, 5, 9]}),
    "Decision tree": (DecisionTreeClassifier(random_state=SEED), {"clf__max_depth": [8, 16, None]}),
    "Random forest": (RandomForestClassifier(n_estimators=150, random_state=SEED), {"clf__max_depth": [12, None]}),
    "Support vector machine": (SVC(), {"clf__C": [1, 10, 100]}),
    "Logistic regression": (LogisticRegression(max_iter=3000), {"clf__C": [0.1, 1, 10]}),
    "Multi-layer perceptron": (MLPClassifier(hidden_layer_sizes=(64,), max_iter=1000, random_state=SEED),
                               {"clf__alpha": [1e-4, 1e-3]}),
}
mi = partial(mutual_info_classif, random_state=SEED)
rows, fitted = [], {}
for name, (clf, grid) in models.items():
    for fs in ("all", "selected"):
        steps, g = [("scale", StandardScaler())], dict(grid)
        if fs == "selected":
            steps.append(("mi", SelectKBest(mi)))
            g["mi__k"] = [20, 40, 60]
        steps.append(("clf", clf))
        gs = GridSearchCV(Pipeline(steps), g, cv=cv, scoring="f1_macro", n_jobs=-1).fit(Xtr, ytr, **fit_kw)
        best = gs.best_estimator_
        pred = best.predict(Xte)
        for k in range(20):
            best.predict(Xte[k % len(Xte):k % len(Xte) + 1])          # warm-up
        t = time.perf_counter()
        for k in range(1000):
            best.predict(Xte[k % len(Xte):k % len(Xte) + 1])
        ms = (time.perf_counter() - t)                                  # total s for 1000 = ms per call
        rows.append({"classifier": name, "features": fs,
                     "n_features": gs.best_params_.get("mi__k", X.shape[1]),
                     "macro_f1": f1_score(yte, pred, average="macro"),
                     "accuracy": accuracy_score(yte, pred),
                     "precision": precision_score(yte, pred, average="macro", zero_division=0),
                     "recall": recall_score(yte, pred, average="macro", zero_division=0),
                     "predict_ms": ms, "settings": str(gs.best_params_)})
        fitted[(name, fs)] = (best, pred)
        r = rows[-1]
        print(f"{name:24s} {fs:8s} F1 {r['macro_f1']:.4f}  acc {r['accuracy']:.4f}  {ms:.3f} ms  {gs.best_params_}")

res = pd.DataFrame(rows)
res.to_csv(os.path.join("results", "table5_exp1.csv"), index=False)
table5 = res.pivot(index="classifier", columns="features", values=["macro_f1", "predict_ms"])
print("\nTable 5\n", table5.round(4))
best_row = res.sort_values(["macro_f1", "predict_ms"], ascending=[False, True]).iloc[0]
best, pred = fitted[(best_row.classifier, best_row.features)]
labels = sorted(set(y))
cm = confusion_matrix(yte, pred, labels=labels)
pd.DataFrame(cm, index=labels, columns=labels).to_csv(os.path.join("results", "exp1_confusion.csv"))
pd.DataFrame({"gesture": labels, "f1": f1_score(yte, pred, labels=labels, average=None, zero_division=0)}) \
    .to_csv(os.path.join("results", "exp1_per_gesture.csv"), index=False)
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(labels)), labels, rotation=45, ha="right"); ax.set_yticks(range(len(labels)), labels)
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, cm[i, j], ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xlabel("predicted"); ax.set_ylabel("true")
    ax.set_title(f"{best_row.classifier} ({best_row.features} features)")
    fig.tight_layout(); fig.savefig(os.path.join("results", "exp1_confusion.png"), dpi=150)
except Exception as e:
    print("(no confusion-matrix picture:", e, ")")
if best_row.features == "selected":
    kept = np.array(FEATURE_NAMES)[best.named_steps["mi"].get_support()]
    print("features kept by Mutual Information:", list(kept))
joblib.dump({"pipeline": best, "name": best_row.classifier, "feature_set": best_row.features,
             "split": split_note}, os.path.join("results", "gesture_model.joblib"))
print(f"\nBEST: {best_row.classifier}, {best_row.features} features, macro F1 {best_row.macro_f1:.4f}, "
      f"{best_row.predict_ms:.3f} ms -> saved results/gesture_model.joblib (the app now uses it)")