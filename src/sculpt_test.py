"""
sculpt_test.py - Step 1: sculpting test with a FAKE fingertip (no camera yet).

Run from your project folder (the one that contains src/):
    python src/sculpt_test.py --verts 50000

--verts can be 5000, 50000 or 500000. Close the window to stop.
The brush repeats: pull (bump) -> push (dent) -> smooth, 4 seconds each.
FPS and per-stage timings print every second and are saved to results/.
"""
import argparse
import csv
import math
import time
from pathlib import Path

import numpy as np
import open3d as o3d

import sculpt

ACTIONS = ["pull", "push", "smooth"]
ACTION_SECONDS = 4.0
RADIUS = 0.25      # brush radius (sphere radius is 1.0)
SPEED = 0.25       # displacement per second at the brush centre
WARMUP_S = 2.0     # ignored when computing the final average


def fake_fingertip(t):
    """A point gliding over the front of the sphere (stands in for the real fingertip)."""
    x = 0.6 * math.cos(t)
    y = 0.6 * math.sin(1.3 * t)
    z = math.sqrt(1.0 - x * x - y * y)
    return np.array([x, y, z])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verts", type=int, default=50000, choices=sorted(sculpt.SIZES))
    ap.add_argument("--seconds", type=float, default=0,
                    help="auto-close after N seconds (0 = run until the window is closed)")
    args = ap.parse_args()

    mesh = sculpt.make_sphere(args.verts)
    n = len(mesh.vertices)
    print(f"Mesh: {n:,} vertices. Building neighbour table (big meshes take a while)...")
    t_build = time.perf_counter()
    W = sculpt.build_smoother(mesh)
    print(f"Neighbour table built in {time.perf_counter() - t_build:.1f}s. Close the window to stop.")

    vis = o3d.visualization.Visualizer()
    if not vis.create_window(f"Sculpt test - {n:,} vertices", width=960, height=720):
        print("Could not open a window. Update your graphics driver and try again.")
        return
    vis.add_geometry(mesh)
    vis.get_render_option().background_color = np.array([0.08, 0.08, 0.10])
    ctr = vis.get_view_control()
    ctr.set_lookat([0, 0, 0])
    ctr.set_front([0, 0, 1])
    ctr.set_up([0, 1, 0])
    ctr.set_zoom(0.7)

    V = np.asarray(mesh.vertices)      # live view of the mesh: edits change the mesh directly
    rows = []                          # per-frame log
    start = last = time.perf_counter()
    win_start, win = start, []

    while vis.poll_events():
        now = time.perf_counter()
        loop_s = now - last
        last = now
        dt = min(loop_s, 0.1)
        t = now - start
        if args.seconds and t > args.seconds:
            break
        action = ACTIONS[int(t // ACTION_SECONDS) % len(ACTIONS)]

        # 1) select vertices near the fingertip and edit them
        t0 = time.perf_counter()
        idx, w = sculpt.select(V, fake_fingertip(t), RADIUS)
        N = np.asarray(mesh.vertex_normals)
        if action == "pull":
            sculpt.displace(V, N, idx, w, +SPEED * dt)
        elif action == "push":
            sculpt.displace(V, N, idx, w, -SPEED * dt)
        else:
            sculpt.smooth(V, W, idx, w, min(0.8, 10 * dt))
        t1 = time.perf_counter()

        # 2) recompute normals so the lighting follows the new shape
        mesh.compute_vertex_normals()
        t2 = time.perf_counter()

        # 3) draw
        vis.update_geometry(mesh)
        vis.update_renderer()
        t3 = time.perf_counter()

        edit_ms, normals_ms, render_ms = (t1 - t0) * 1e3, (t2 - t1) * 1e3, (t3 - t2) * 1e3
        rows.append([round(t, 4), action, round(edit_ms, 3), round(normals_ms, 3),
                     round(render_ms, 3), round(loop_s * 1e3, 3)])
        win.append((edit_ms, normals_ms, render_ms, loop_s * 1e3))

        if now - win_start >= 1.0 and win:
            m = np.mean(win, axis=0)
            print(f"{n:>9,} verts | {action:<6} | FPS {1000 / m[3]:5.1f} | "
                  f"edit {m[0]:6.1f} ms | normals {m[1]:6.1f} ms | render {m[2]:6.1f} ms")
            win_start, win = now, []

    vis.destroy_window()

    # save the log and print the overall result
    out_dir = Path(__file__).resolve().parent.parent / "results"
    out_dir.mkdir(exist_ok=True)
    out_file = out_dir / f"sculpt_test_{n}.csv"
    with open(out_file, "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["time_s", "action", "edit_ms", "normals_ms", "render_ms", "loop_ms"])
        wr.writerows(rows)

    steady = [r for r in rows if r[0] > WARMUP_S]
    if steady:
        mean_loop = np.mean([r[5] for r in steady])
        print(f"\nAverage over the run (first {WARMUP_S:.0f}s ignored): {1000 / mean_loop:.1f} FPS")
    print(f"Saved {len(rows)} frames to {out_file}")


if __name__ == "__main__":
    main()
