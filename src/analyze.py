"""
analyze.py - turn the experiment logs into result tables and a chart for Chapter 4.

Run:  python src/analyze.py
Reads results/exp2_run*.csv, exp3-one_run*.csv, exp3-two_run*.csv, exp4_run*.csv and writes:
  exp2_summary.csv / exp2_by_run.csv / exp2_per_gesture.csv   live accuracy, macro F1, delay, FPS (mean +- SD)
  exp3_summary.csv                          one hand vs two hands: accuracy, drop-outs, FPS
  exp4_summary.csv / exp4_fps.png           FPS and time per stage for each mesh size, GPU load
Only the "measure" frames are used (the first second of each prompt and the exp4 warm-up are ignored).
"""
import glob, os, re
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

R = "results"


def runs(pattern):
    files = sorted(f for f in glob.glob(os.path.join(R, pattern)) if re.search(r"_run\d+\.csv$", f))
    return [(os.path.basename(f), pd.read_csv(f)) for f in files]


def fps_of(t):
    dt = np.diff(np.asarray(t, float))
    dt = dt[dt > 0]
    return 1.0 / dt.mean() if len(dt) else np.nan


def ms(x):
    return f"{np.mean(x):.1f} +- {np.std(x):.1f}"


def gesture_runs(pattern, condition):
    rows, per = [], []
    for name, d in runs(pattern):
        fps = fps_of(d["t"])
        m = d[d.phase == "measure"]
        if m.empty:
            continue
        right = m[m.side == "Right"]
        rows.append({"condition": condition, "run": name, "frames": len(m),
                     "accuracy": m.correct.mean(),
                     "macro_f1": f1_score(m.asked, m.recognised, labels=sorted(m.asked.unique()), average="macro", zero_division=0),
                     "right_dropout_rate": 1 - (right.right_seen.astype(bool) & ~right.right_held.astype(bool)).mean() if len(right) else np.nan,
                     "frame_age_ms": m.frame_age_ms.mean(), "track_ms": m.track_ms.mean(), "fps": fps})
        per.append(m.groupby(["side", "asked"]).correct.mean().rename(name))
    return rows, per


out = []
r2, p2 = gesture_runs("exp2_run*.csv", "exp2")
if r2:
    df = pd.DataFrame(r2); df.to_csv(os.path.join(R, "exp2_by_run.csv"), index=False)
    s = {"runs": len(df), "accuracy": ms(df.accuracy * 100) + " %", "macro_f1": ms(df.macro_f1 * 100) + " %",
         "delay_ms": ms(df.frame_age_ms), "fps": ms(df.fps)}
    pd.DataFrame([s]).to_csv(os.path.join(R, "exp2_summary.csv"), index=False)
    pd.concat(p2, axis=1).assign(mean=lambda x: x.mean(axis=1)).to_csv(os.path.join(R, "exp2_per_gesture.csv"))
    out.append(("Experiment 2", s))

r3 = gesture_runs("exp3-one_run*.csv", "one hand")[0] + gesture_runs("exp3-two_run*.csv", "two hands")[0]
if r3:
    df = pd.DataFrame(r3)
    summ = df.groupby("condition").agg(runs=("run", "count"), accuracy=("accuracy", "mean"), accuracy_sd=("accuracy", "std"),
                                       dropout=("right_dropout_rate", "mean"), fps=("fps", "mean"), fps_sd=("fps", "std"),
                                       delay_ms=("frame_age_ms", "mean")).reset_index()
    summ.to_csv(os.path.join(R, "exp3_summary.csv"), index=False)
    out.append(("Experiment 3", summ.round(3).to_string(index=False)))

r4 = runs("exp4_run*.csv")
if r4:
    rows = []
    for name, d in r4:
        for lvl, g in d[d.phase == "measure"].groupby("level"):
            rows.append({"run": name, "level": int(lvl), "vertices": int(g.vertices.iloc[0]), "fps": fps_of(g.t),
                         **{c: g[c].mean() for c in ("frame_age_ms", "track_ms", "main_ms", "pick_ms", "edit_ms",
                                                      "normals_ms", "upload_ms")},
                         "gpu_util": pd.to_numeric(g.gpu_util, errors="coerce").mean(),
                         "gpu_mem_mb": pd.to_numeric(g.gpu_mem_mb, errors="coerce").max()})
    df = pd.DataFrame(rows)
    summ = df.groupby(["level", "vertices"]).agg(fps=("fps", "mean"), fps_sd=("fps", "std"),
                                                 delay_ms=("frame_age_ms", "mean"), track_ms=("track_ms", "mean"),
                                                 pick_ms=("pick_ms", "mean"), edit_ms=("edit_ms", "mean"),
                                                 normals_ms=("normals_ms", "mean"), upload_ms=("upload_ms", "mean"),
                                                 main_ms=("main_ms", "mean"), gpu_util=("gpu_util", "mean"),
                                                 gpu_mem_mb=("gpu_mem_mb", "max")).reset_index()
    summ.to_csv(os.path.join(R, "exp4_summary.csv"), index=False)
    out.append(("Experiment 4", summ.round(2).to_string(index=False)))
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(7, 4.2))
        ax.errorbar(summ.vertices, summ.fps, yerr=summ.fps_sd.fillna(0), marker="o", capsize=4, color="#2f5b8a")
        ax.axhline(30, ls="--", color="#c0392b"); ax.text(summ.vertices.min(), 30.6, "30 fps (real-time threshold)", color="#c0392b")
        ax.set_xscale("log"); ax.set_xlabel("mesh size (vertices, log scale)"); ax.set_ylabel("frames per second")
        ax.set_title("Frame rate falls as the mesh grows"); ax.grid(alpha=0.3)
        fig.tight_layout(); fig.savefig(os.path.join(R, "exp4_fps.png"), dpi=150)
    except Exception as e:
        print("(no chart:", e, ")")

if not out:
    print("No experiment logs found in results/. Run the tests first (see experiments.py).")
for title, s in out:
    print(f"\n=== {title} ===\n{s}")
print("\nTables saved in results/")