"""
experiments.py - test modes for Experiments 2, 3 and 4 (started with  python src/app.py --test ...).

exp2      live gesture test: the panel asks for each gesture of Table 4 (5 s each, first 1 s ignored),
          and every frame logs what was asked, what was recognised, delay and timing.
exp3-one  one hand vs two hands, condition ONE: only the right hand in view, right-hand gestures asked.
exp3-two  condition TWO: the same right-hand gestures, while the left hand stays in view making a fist.
exp4      mesh size and hardware limits: poly levels 5-8 are loaded one after another; at each level an
          automatic brush stroke edits the mesh for 20 s (after 5 s warm-up) while the camera tracking keeps
          running, and GPU load / memory are read from nvidia-smi every second.
          Keep your hands OUT of the camera view during exp4.
Logs: results/<test>_run<N>.csv  (use --run 1, 2, 3 for the three repeats). Analyse with analyze.py.
"""
import csv, os, shutil, subprocess, threading, time
import numpy as np
from brushes import Stroke, pick

PROMPT_S, IGNORE_S, READY_S = 5.0, 1.0, 3.0
RIGHT = [("Right", g) for g in ("open", "pinch", "fist", "two", "telephone", "neutral")]
LEFT = [("Left", g) for g in ("fist", "L", "blade", "open", "neutral")]
PROMPTS = {"exp2": RIGHT + LEFT, "exp3-one": RIGHT, "exp3-two": RIGHT}
EXP4_LEVELS, WARMUP_S, MEASURE_S = [5, 6, 7, 8], 5.0, 20.0


class GPUMonitor:
    """Reads GPU utilisation (%) and memory used (MB) from nvidia-smi once per second."""

    def __init__(self):
        self.util = self.mem = ""
        self.ok = shutil.which("nvidia-smi") is not None
        self.running = self.ok
        if self.ok:
            threading.Thread(target=self._loop, daemon=True).start()
        else:
            print("[exp] nvidia-smi not found: GPU columns stay empty")

    def _loop(self):
        while self.running:
            try:
                out = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used",
                                      "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=3)
                u, m = out.stdout.strip().splitlines()[0].split(",")
                self.util, self.mem = u.strip(), m.strip()
            except Exception:
                pass
            time.sleep(1.0)


class TestRunner:
    def __init__(self, mode, run):
        self.mode, self.run, self.done = mode, run, False
        os.makedirs("results", exist_ok=True)
        self.path = os.path.join("results", f"{mode}_run{run}.csv")
        self.f = open(self.path, "w", newline="")
        self.w = csv.writer(self.f)
        self.t0 = None
        if mode == "exp4":
            self.gpu = GPUMonitor()
            self.level_i, self.level_t0, self.stroke, self.phase = -1, None, None, "ready"
            self.w.writerow(["t", "level", "vertices", "phase", "frame_age_ms", "track_ms", "main_ms",
                             "pick_ms", "edit_ms", "normals_ms", "upload_ms", "gpu_util", "gpu_mem_mb", "hands"])
        else:
            self.prompts = PROMPTS[mode]
            self.w.writerow(["t", "prompt_i", "side", "asked", "phase", "recognised", "correct", "right_seen",
                             "right_held", "left_seen", "left_held", "frame_age_ms", "track_ms", "main_ms", "vertices"])
        print(f"[exp] {mode} run {run} -> {self.path}")

    # ---------------------------------------------------------------- exp4: automatic edits
    def work(self, app, cam, now):
        """Called every frame before drawing. Only exp4 edits the mesh. Returns stage times (ms)."""
        times = {"pick": 0.0, "edit": 0.0, "normals": 0.0, "upload": 0.0}
        if self.mode != "exp4" or self.done:
            return times
        if self.t0 is None:
            self.t0 = now
        if self.level_t0 is None or now - self.level_t0 > WARMUP_S + MEASURE_S:
            self.level_i += 1
            if self.level_i >= len(EXP4_LEVELS):
                self.finish()
                return times
            app._build_mesh(EXP4_LEVELS[self.level_i])
            self.level_t0, self.stroke = now, None
        self.phase = "warmup" if now - self.level_t0 < WARMUP_S else "measure"
        t = now - self.level_t0
        a = 2 * np.pi * t / 4.0                                   # fake fingertip: a circle on screen
        px = np.array([cam.w * (0.5 + 0.12 * np.cos(a)), cam.h * (0.5 + 0.12 * np.sin(a))])
        tool = ("pull", "push", "smooth")[int(t // 2) % 3]        # 2 s pull, 2 s push, 2 s smooth
        N = np.asarray(app.mesh.vertex_normals)
        s = time.perf_counter()
        i = pick(app.V, N, cam, px, app.spacing)
        times["pick"] = (time.perf_counter() - s) * 1000
        if i is None:
            return times
        if self.stroke is None or self.stroke.tool != tool:
            self.stroke = Stroke(tool, app.V, N, i, 0.3, 0.7, 0.5)
        s = time.perf_counter()
        self.stroke.follow(app.V, N, i)
        self.stroke.apply(app.V, N, app.W, np.zeros(3), 1 / 30)
        times["edit"] = (time.perf_counter() - s) * 1000
        s = time.perf_counter(); app.mesh.compute_vertex_normals(); times["normals"] = (time.perf_counter() - s) * 1000
        s = time.perf_counter(); app._upload_mesh(); times["upload"] = (time.perf_counter() - s) * 1000
        return times

    # ---------------------------------------------------------------- every frame: log + panel text
    def log(self, app, by, g_tool, g_hold, now, age, track_ms, main_ms, times, n_hands):
        if self.done:
            return f"TEST {self.mode} run {self.run} finished\nsaved {self.path}"
        if self.t0 is None:
            self.t0 = now
        t = now - self.t0
        if self.mode == "exp4":
            lvl = EXP4_LEVELS[self.level_i] if 0 <= self.level_i < len(EXP4_LEVELS) else ""
            self.w.writerow([round(t, 3), lvl, len(app.V), self.phase, round(age, 2), round(track_ms, 2),
                             round(main_ms, 2), *(round(times[k], 2) for k in ("pick", "edit", "normals", "upload")),
                             self.gpu.util, self.gpu.mem, n_hands])
            left = WARMUP_S + MEASURE_S - (now - self.level_t0) if self.level_t0 else 0
            return (f"TEST exp4 run {self.run} - KEEP HANDS OUT OF VIEW\n"
                    f"level {lvl} ({len(app.V):,} vertices) {self.phase} {left:4.1f} s\n"
                    f"GPU {self.gpu.util}%  {self.gpu.mem} MB")
        if t < READY_S:
            return f"TEST {self.mode} run {self.run}: get ready... {READY_S - t:3.1f} s"
        k = int((t - READY_S) // PROMPT_S)
        if k >= len(self.prompts):
            self.finish()
            return f"TEST {self.mode} finished\nsaved {self.path}"
        side, asked = self.prompts[k]
        in_prompt = (t - READY_S) - k * PROMPT_S
        phase = "ignore" if in_prompt < IGNORE_S else "measure"
        got = g_tool if side == "Right" else g_hold
        rs, ls = by.get("Right"), by.get("Left")
        self.w.writerow([round(t, 3), k, side, asked, phase, got, int(got == asked),
                         int(rs is not None), int(bool(rs and rs["held"])), int(ls is not None), int(bool(ls and ls["held"])),
                         round(age, 2), round(track_ms, 2), round(main_ms, 2), len(app.V)])
        extra = "   (left hand: keep a FIST in view)" if self.mode == "exp3-two" else ""
        return (f"TEST {self.mode} run {self.run}  {k + 1}/{len(self.prompts)}{extra}\n"
                f">>> {side.upper()} hand: {asked.upper()}  ({PROMPT_S - in_prompt:3.1f} s)\n"
                f"recognised: {got}")

    def finish(self):
        if not self.done:
            self.done = True
            self.f.close()
            if self.mode == "exp4":
                self.gpu.running = False
            print(f"[exp] finished, saved {self.path}")