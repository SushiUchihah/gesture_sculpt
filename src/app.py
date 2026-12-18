"""
app.py - gesture sculpting v2: ONE window (Open3D GUI).

  3D view   : subdivided cube + hand skeleton (lines) + red brush cursor
  top-left  : small camera picture (picture-in-picture)
  right     : settings panel (tool, poly level, brush size, softness, smooth strength)

  TOOL hand (right): open = move cursor, pinch = sculpt, release = stroke ends
  HOLD hand (left) : fist + move = rotate view, pinch + move up/down = zoom
  Keys: 1 grab 2 pull 3 push 4 smooth 5 flatten | = / - brush size | U undo | R reset | S save | Q quit

Camera capture + hand tracking run in a background thread; the window only shows the
newest result, so nothing queues up. Timing per stage -> results/app_log_<vertices>.csv

Run:  python src/app.py --no-flip
"""
import argparse, csv, os, threading, time
import cv2
import numpy as np
import open3d as o3d
import open3d.visualization.gui as gui  # type: ignore
import open3d.visualization.rendering as rendering  # type: ignore

from hands import HandTracker, draw, open_camera, CONNECTIONS
from gestures import classify, StableGesture, hand_size, pinch_ratio, PINCH_ON, PINCH_OFF, scissor_gap
from cut import cut_plane, split_part, remove_vertices_of
from classifier import GestureModel
from experiments import TestRunner
from brushes import TOOLS, GLCamera, Stroke, Undo, build_smoother, pick, EdgeGraph, FollowGrab, PartMove, part_radius, silhouette, PointGrab
from stability import HandStabilizer

ZOOM_GAIN = 2.0        # L-gesture zoom: moving the hand half the picture width = about 2.7x bigger
ZOOM_DEADZONE = 0.02   # ignore wrist movements smaller than 2 % of the picture width
CUT_DWELL = 3.0        # hold the scissors line steady this many seconds to cut
CUT_STEADY_PX = 25     # moving the fingertips more than 25 pixels restarts the count ...
CUT_STEADY_DEG = 6     # ... and so does turning the line more than 6 degrees
CUT_GRACE = 9          # the count survives 9 unclear frames (0.3 s)
SLIDE_DIST = 0.15      # focus slide: left blade hand must move 15 % of the picture width ...
SLIDE_TIME = 0.8       # ... within 0.8 s
FOCUS_PAUSE = 3.0      # after a slide the left hand is ignored for 3 s (time to bring it back)
SWIPE_DIST = 0.15      # view lock: left fist must move 15 % of the view width ...
SWIPE_TIME = 0.8       # ... within 0.8 s to turn one face
SNAP_PAUSE = 1.0       # after a turn the left hand is ignored for 1 s
PHOTO_FLIP = True     # if your photo shows upside down, change this to True
GROW_DELAY = 3.0       # grab: hold the pinch still this long before the red area starts to widen
LOW_POLY_MAX = 100     # up to this many vertices (poly levels 0-2): grab moves single vertices
SELECT_HOLD = 1.5      # low poly: hold the pinch still this long to also select the vertex behind
GROW_SLOW = 0.4        # widening speed, 0.4 = 40 % of the Follow speed slider
STILL_PX = 8           # moving more than 8 pixels counts as "moved" (smaller = jitter)

ap = argparse.ArgumentParser()
ap.add_argument("--cam", default="http://127.0.0.1:4747/video", help="camera number or video link")
ap.add_argument("--rotate", type=int, default=0, choices=[0, 90, 180, 270])
ap.add_argument("--no-flip", action="store_true", help="do not mirror the camera picture")
ap.add_argument("--swap-hands", action="store_true", help="left hand = tool, right hand = hold")
ap.add_argument("--test", choices=["exp2", "exp3-one", "exp3-two", "exp4"], help="run an experiment (experiments.py)")
ap.add_argument("--run", type=int, default=1, help="repeat number of the experiment (1, 2, 3)")
ap.add_argument("--rules", action="store_true", help="use the geometric rules even if a trained classifier exists")
ap.add_argument("--view", default="top", choices=["top", "front"],
                help="top = phone looks down at the back of the hands; front = camera faces you (palms)")
ap.add_argument("--level", type=int, default=6, choices=range(0, 9), help="start poly level (6 = 25k vertices)")
ap.add_argument("--track-width", type=int, default=640, help="image width given to MediaPipe (smaller = faster)")
args = ap.parse_args()
KEY_DOWN = getattr(gui.KeyEvent, "DOWN", None) or gui.KeyEvent.Type.DOWN
TOOL_HAND, HOLD_HAND = ("Left", "Right") if args.swap_hands else ("Right", "Left")


def cube_mesh(level):
    """2 x 2 x 2 cube, each triangle split in 4, `level` times: 6 * 4^level + 2 vertices."""
    m = o3d.geometry.TriangleMesh.create_box(2.0, 2.0, 2.0)
    m.translate((-1.0, -1.0, -1.0))
    m.merge_close_vertices(1e-6)
    m.remove_duplicated_vertices()
    if level > 0:
        m = m.subdivide_midpoint(number_of_iterations=level)
    m.compute_vertex_normals()
    return m


def verts_for(level):
    return 6 * 4 ** level + 2


class App:
    def __init__(self):
        gui.Application.instance.initialize()
        self.window = w = gui.Application.instance.create_window("Gesture Sculpt", 1400, 860)
        em = w.theme.font_size

        # ---------- 3D view
        self.view = gui.SceneWidget()
        self.view.scene = rendering.Open3DScene(w.renderer)
        self.view.scene.set_background([0.13, 0.13, 0.15, 1.0])
        self.view.scene.set_lighting(rendering.Open3DScene.LightingProfile.NO_SHADOWS, (-0.5, -0.8, -0.6))
        self.view.set_on_mouse(self._on_mouse)
        w.add_child(self.view)

        self.mat_mesh = rendering.MaterialRecord()
        self.mat_mesh.shader = "defaultLit"
        self.mat_mesh.base_color = [0.85, 0.70, 0.55, 1.0]
        self.mat_line = rendering.MaterialRecord()
        self.mat_line.shader = "unlitLine"
        self.mat_line.line_width = 3 * w.scaling
        self.mat_dot = rendering.MaterialRecord()
        self.mat_dot.shader = "defaultUnlit"
        self.mat_dot.base_color = [0.95, 0.15, 0.15, 1.0]

        # ---------- camera picture-in-picture (added after the 3D view = drawn on top)
        self.pip = gui.ImageWidget(o3d.geometry.Image(np.zeros((240, 320, 3), np.uint8)))
        w.add_child(self.pip)

        # ---------- settings panel
        p = self.panel = gui.Vert(0.2 * em, gui.Margins(em, em, em, em))
        p.background_color = gui.Color(0.18, 0.18, 0.2, 1.0)

        p.add_child(gui.Label("Tool"))
        self.tool_box = gui.Combobox()
        for t in TOOLS:
            self.tool_box.add_item(t)
        self.tool_box.set_on_selection_changed(lambda text, i: self._set_tool(i))
        p.add_child(self.tool_box)

        self.level_label = gui.Label("")
        p.add_child(self.level_label)
        self.level_slider = gui.Slider(gui.Slider.INT)
        self.level_slider.set_limits(0, 8)
        self.level_slider.int_value = args.level
        self.level_slider.set_on_value_changed(lambda v: self._build_mesh(int(v)))
        p.add_child(self.level_slider)

        self.radius = 0.30
        p.add_child(gui.Label("Brush size"))
        self.radius_slider = self._slider(0.05, 0.8, self.radius, lambda v: setattr(self, "radius", v))
        self.softness = 0.7
        p.add_child(gui.Label("Softness (0 = hard edge, 1 = soft)"))
        self.soft_slider = self._slider(0.0, 1.0, self.softness, lambda v: setattr(self, "softness", v))
        self.smooth_strength = 0.5
        p.add_child(gui.Label("Smooth strength"))
        self._slider(0.0, 1.0, self.smooth_strength, lambda v: setattr(self, "smooth_strength", v))
        self.follow_speed, self.follow_stiffness, self.follow_reset, self.follow_last = 0.6, 0.5, True, None
        p.add_child(gui.Label("Follow speed (grab area growth / s)"))
        self._slider(0.0, 2.0, self.follow_speed, lambda v: setattr(self, "follow_speed", v))
        p.add_child(gui.Label("Follow stiffness (0 = only tip, 1 = all)"))
        self._slider(0.0, 1.0, self.follow_stiffness, lambda v: setattr(self, "follow_stiffness", v))
        fr_cb = gui.Checkbox("Reset follow on release")
        fr_cb.checked = True
        fr_cb.set_on_checked(lambda c: setattr(self, "follow_reset", c))
        p.add_child(fr_cb)

        row = gui.Horiz(0.5 * em)
        b = gui.Button("Undo"); b.set_on_clicked(self._undo); row.add_child(b)
        b = gui.Button("Reset"); b.set_on_clicked(self._reset); row.add_child(b)
        p.add_child(row)
        row = gui.Horiz(0.5 * em)
        b = gui.Button("+ Cube"); b.set_on_clicked(lambda: self._add_shape("cube")); row.add_child(b)
        b = gui.Button("+ Sphere"); b.set_on_clicked(lambda: self._add_shape("sphere")); row.add_child(b)
        b = gui.Button("- Remove"); b.set_on_clicked(self._remove_part); row.add_child(b)
        p.add_child(row)
        cb = gui.Checkbox("Camera picture")
        cb.checked = True
        cb.set_on_checked(lambda c: setattr(self.pip, "visible", c))
        p.add_child(cb)
        self.mirror_on, self.mirror_faces = False, {}
        self.mirror_cb = gui.Checkbox("Mirror this face (left half is real)")
        self.mirror_cb.set_on_checked(self._set_mirror)
        p.add_child(self.mirror_cb)
        self.view_lock = False
        self.axis_on = [True, True, True]
        vl = gui.Checkbox("View lock (snap to X / Y / Z faces)")
        vl.set_on_checked(self._set_view_lock)
        p.add_child(vl)
        self.view_label = gui.Label("free view")
        p.add_child(self.view_label)
        self.refs, self.ref_alpha, self.drag_last = {}, 0.5, None
        p.add_child(gui.Label("Reference photo (this face)"))
        row = gui.Horiz(0.5 * em)
        b = gui.Button("Add photo..."); b.set_on_clicked(self._choose_photo); row.add_child(b)
        b = gui.Button("Remove"); b.set_on_clicked(self._clear_photo); row.add_child(b)
        b = gui.Button("Rotate"); b.set_on_clicked(self._rotate_photo); row.add_child(b)
        p.add_child(row)
        p.add_child(gui.Label("Photo brightness"))
        self._slider(0.1, 1.0, self.ref_alpha, self._set_ref_alpha)
        self.opacity = 1.0
        p.add_child(gui.Label("Object opacity"))
        self._slider(0.1, 1.0, self.opacity, self._set_opacity)
        p.add_child(gui.Label("Timing (ms)"))
        self.stats = gui.Label("waiting for camera...")
        p.add_child(self.stats)
        w.add_child(p)

        w.set_on_layout(self._layout)
        w.set_on_key(self._on_key)
        w.set_on_close(self._on_close)

        # ---------- state
        self.tool = "grab"
        self.yaw, self.pitch, self.dist = np.radians(35), np.radians(25), 5.5
        self.yaw_goal, self.pitch_goal, self.swipe = self.yaw, self.pitch, None
        self.stroke, self.undo_stack = None, Undo()
        self.mstroke = None
        self.stable = {TOOL_HAND: StableGesture(2), HOLD_HAND: StableGesture(3)}   # left: 3 frames so fist/L never mix
        self.zoom_anchor = None
        self.last_tool_g = "none"
        self.cut_lock, self.cut_pending, self.scissors_closed = None, None, False
        self.cut_miss, self.cut_info, self.cut_aim, self.cut_ready = 0, "", None, True
        self.target, self.target_goal = np.zeros(3), np.zeros(3)     # point the view turns around
        self.focus_i, self.slide, self.left_pause_until = 0, None, 0.0
        self.hands_stab = HandStabilizer(mirrored=not args.no_flip, view=args.view)
        self.model = None if args.rules else GestureModel.load_if_exists()      # Experiment 1's best classifier
        self.runner = TestRunner(args.test, args.run) if args.test else None
        self.hold_prev = None
        self.last_t = time.perf_counter()
        self.fps = 0.0
        self._build_mesh(args.level)

        # ---------- capture + tracking thread
        self.cap = open_camera(args.cam)
        self.tracker = HandTracker()
        self.lock, self.latest, self.pending, self.running = threading.Lock(), None, False, True
        os.makedirs("results", exist_ok=True)
        self.log_file = None
        self._open_log()
        self.thread = threading.Thread(target=self._track_loop, daemon=True)
        self.thread.start()

    # ------------------------------------------------------------------ UI helpers
    def _slider(self, lo, hi, val, fn):
        s = gui.Slider(gui.Slider.DOUBLE)
        s.set_limits(lo, hi)
        s.double_value = val
        s.set_on_value_changed(fn)
        self.panel.add_child(s)
        return s

    def _layout(self, ctx):
        r = self.window.content_rect
        pw = int(18 * self.window.theme.font_size)
        self.view.frame = gui.Rect(r.x, r.y, r.width - pw, r.height)
        self.panel.frame = gui.Rect(r.get_right() - pw, r.y, pw, r.height)
        self.pip.frame = gui.Rect(r.x + 10, r.y + 10, 320, 240)
        bbox = o3d.geometry.AxisAlignedBoundingBox([-2, -2, -2], [2, 2, 2])
        self.view.setup_camera(45.0, bbox, [0, 0, 0])
        self._apply_camera()
        self._refresh_ref()

    def _apply_camera(self):
        if not self.view_lock:
            self.pitch = float(np.clip(self.pitch, -1.45, 1.45))
        self.dist = float(np.clip(self.dist, 2.5, 15.0))
        eye = self.target + self.dist * np.array([np.cos(self.pitch) * np.sin(self.yaw), np.sin(self.pitch),
                                                  np.cos(self.pitch) * np.cos(self.yaw)])
        c = np.cos(self.pitch)
        if c > 0.01:
            up = [0, 1, 0]
        elif c < -0.01:
            up = [0, -1, 0]                          # gone over the top: upside down
        else:
            up = [0, 0, -float(np.sign(np.sin(self.pitch)))]
        self.view.scene.camera.look_at(self.target.tolist(), eye.tolist(), up)
        fr = self.view.frame
        aspect = max(fr.width, 1) / max(fr.height, 1)
        hh = self.dist * np.tan(np.radians(45.0) / 2)          # same size on screen at the target distance
        cam = self.view.scene.camera
        if self.view_lock:                                      # like Blender's numpad views: no perspective
            cam.set_projection(rendering.Camera.Projection.Ortho, -hh * aspect, hh * aspect, -hh, hh, 0.1, 100.0)
        else:
            cam.set_projection(45.0, aspect, 0.1, 100.0, rendering.Camera.FovType.Vertical)

    def _focus_step(self, step):
        """Move the view centre to the next (+1) or previous (-1) part; loops around."""
        self.graph.part_of(0)
        labels = self.graph.labels
        parts = sorted((np.nonzero(labels == k)[0] for k in np.unique(labels)), key=lambda p: p.min())
        self.focus_i = (self.focus_i + step) % len(parts)
        self.target_goal = self.V[parts[self.focus_i]].mean(axis=0)
        self.focus_count = len(parts)
    def _new_stroke(self, i, N):
        if self.tool == "grab":
            if len(self.V) <= LOW_POLY_MAX:
                return PointGrab(self.V, N, i)
            r0 = self.radius if (self.follow_reset or self.follow_last is None) else self.follow_last
            return FollowGrab(self.V, N, self.W, self.graph, i, r0, self.softness,
                              self.follow_speed, self.follow_stiffness)
        return Stroke(self.tool, self.V, N, i, self.radius, self.softness, self.smooth_strength)

    def _mirror_index(self, i):
        """The vertex on the other side of the mirror plane."""
        p = self.V[i].copy()
        p[self.mirror_axis] = -p[self.mirror_axis]
        return int(np.argmin(((self.V - p) ** 2).sum(axis=1)))
    def _set_view_lock(self, on):
        self.view_lock = on
        q = np.pi / 2
        if on:
            self.yaw_goal = round(self.yaw / q) * q
            self.pitch_goal = round(self.pitch / q) * q
        else:
            self.pitch = float(np.clip((self.pitch + np.pi) % (2 * np.pi) - np.pi, -1.45, 1.45))
            self._apply_camera()
        self._apply_camera()
        self._update_view_label()

    def _update_view_label(self):
        self.view_label.text = ("looking at face: " + self._face_name()) if self.view_lock else "free view"
        self._refresh_mirror()
        self._refresh_ref()

    def _snap_step(self, dx, dy):
        """One swipe = one 90 degree turn; the turns go round in a circle."""
        q = np.pi / 2
        if abs(dx) >= abs(dy):
            flip = -1 if int(round(self.pitch_goal / q)) % 4 == 2 else 1      # upside down: left and right swap
            self.yaw_goal += flip * (q if dx < 0 else -q)
        else:
            self.pitch_goal += q if dy > 0 else -q
        self._update_view_label()

    def _mirror_plane(self):
        """Mirror axis and real side for the face we look at: the real half is the LEFT half on screen."""
        y, p = self.yaw_goal, self.pitch_goal
        e = np.array([np.cos(p) * np.sin(y), np.sin(p), np.cos(p) * np.cos(y)])
        c = np.cos(p)
        if c > 0.01:
            up = np.array([0.0, 1.0, 0.0])
        elif c < -0.01:
            up = np.array([0.0, -1.0, 0.0])
        else:
            up = np.array([0.0, 0.0, -float(np.sign(np.sin(p)))])
        r = np.cross(-e, up)                           # screen-right direction in the world
        a = int(np.argmax(np.abs(r)))
        return a, (1.0 if r[a] > 0 else -1.0)

    def _symmetrize(self):
        "Mirror this face (right half is real)"
        if len(self.ORIGINAL) != len(self.V):
            return                                    # after a cut the mirror map no longer fits
        a, side = self._mirror_plane()
        if self.mirror_map.get(a) is None:
            from scipy.spatial import cKDTree
            refl = self.ORIGINAL.copy()
            refl[:, a] *= -1
            self.mirror_map[a] = cKDTree(self.ORIGINAL).query(refl)[1]
        idx = self.mirror_map[a]
        src = np.nonzero(self.ORIGINAL[:, a] * side > 1e-6)[0]
        self.V[idx[src]] = self.V[src]
        self.V[idx[src], a] *= -1
        self.V[np.abs(self.ORIGINAL[:, a]) <= 1e-6, a] = 0.0   # the seam stays closed

    def _face_name(self):
        q = np.pi / 2
        faces = ("Front (+Z)", "Right (+X)", "Back (-Z)", "Left (-X)")
        kp = int(round(self.pitch_goal / q)) % 4
        k = int(round(self.yaw_goal / q)) % 4
        if kp == 0:
            return faces[k]
        if kp == 1:
            return "Top (+Y)"
        if kp == 2:
            return faces[(k + 2) % 4] + ", upside down"
        return "Bottom (-Y)"

    def _set_mirror(self, c):
        if not self.view_lock:
            self.mirror_cb.checked = False                # mirror needs View lock
            return
        self.mirror_faces[self._face_name()] = c          # each face remembers its own tick
        self._refresh_mirror(apply=c)

    def _refresh_mirror(self, apply=False):
        self.mirror_on = bool(self.view_lock and self.mirror_faces.get(self._face_name(), False))
        self.mirror_cb.checked = self.mirror_on
        if self.mirror_on and apply:
            self._symmetrize()
            self.mesh.compute_vertex_normals()
        self._tint()

    def _tint(self):
        """Copy half = blue, and a dashed line where the mirror plane is."""
        n = len(self.V)
        if self.mirror_on and len(self.ORIGINAL) == n:
            a, side = self._mirror_plane()
            cols = np.ones((n, 3))
            cols[self.ORIGINAL[:, a] * side < -1e-6] = (0.55, 0.7, 1.0)
            self.mesh.vertex_colors = o3d.utility.Vector3dVector(cols)
            self._upload_mesh()
        elif self.mesh.has_vertex_colors():
            self.mesh.vertex_colors = o3d.utility.Vector3dVector(np.ones((n, 3)))
            self._upload_mesh()
        self._draw_divider()

    def _draw_divider(self):
        sc = self.view.scene
        if sc.has_geometry("divider"):
            sc.remove_geometry("divider")
        if not self.mirror_on:
            return
        a, _ = self._mirror_plane()
        b, c = [k for k in range(3) if k != a]
        h = 1.4
        corners = []
        for u, v in ((-h, -h), (h, -h), (h, h), (-h, h)):
            pt = np.zeros(3)
            pt[b], pt[c] = u, v
            corners.append(pt)
        pts = []
        for k in range(4):
            p0, p1 = corners[k], corners[(k + 1) % 4]
            for s in np.arange(0, 1, 1 / 16):
                pts += [p0 + (p1 - p0) * s, p0 + (p1 - p0) * (s + 1 / 32)]
        ls = o3d.geometry.LineSet()
        ls.points = o3d.utility.Vector3dVector(np.array(pts))
        ls.lines = o3d.utility.Vector2iVector([[k, k + 1] for k in range(0, len(pts), 2)])
        ls.paint_uniform_color([0.3, 0.85, 1.0])
        sc.add_geometry("divider", ls, self.mat_line)

    def _choose_photo(self):
        if not self.view_lock:
            self.view_label.text = "turn on View lock first: the photo belongs to a face"
            return
        dlg = gui.FileDialog(gui.FileDialog.OPEN, "Reference photo", self.window.theme)
        dlg.add_filter(".png .jpg .jpeg .bmp", "Images")
        dlg.add_filter("", "All files")
        dlg.set_on_cancel(self.window.close_dialog)
        dlg.set_on_done(self._photo_chosen)
        self.window.show_dialog(dlg)

    def _photo_chosen(self, path):
        self.window.close_dialog()
        img = cv2.imread(str(path))
        if img is None:
            self.view_label.text = "could not read that image"
            return
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        m = max(img.shape[:2])
        if m > 1024:
            img = cv2.resize(img, None, fx=1024 / m, fy=1024 / m, interpolation=cv2.INTER_AREA)
        self.refs[self._face_name()] = {"rgb": img.astype(np.float32), "cx": 0.0, "cy": 0.0, "scale": 3.0, "mat": None}
        self._draw_photo()

    def _clear_photo(self):
        self.refs.pop(self._face_name(), None)
        self._draw_photo()

    def _set_ref_alpha(self, v):
        self.ref_alpha = v
        for p in self.refs.values():
            p["mat"] = None                                  # rebuild the dimmed picture
        self._draw_photo()

    def _refresh_ref(self):
        self._draw_photo()

    @staticmethod
    def _view_axes(yaw, pitch):
        """Screen-right, screen-up and towards-the-camera directions in the world."""
        e = np.array([np.cos(pitch) * np.sin(yaw), np.sin(pitch), np.cos(pitch) * np.cos(yaw)])
        c = np.cos(pitch)
        if c > 0.01:
            up_ref = np.array([0.0, 1.0, 0.0])
        elif c < -0.01:
            up_ref = np.array([0.0, -1.0, 0.0])
        else:
            up_ref = np.array([0.0, 0.0, -float(np.sign(np.sin(pitch)))])
        right = np.cross(-e, up_ref)
        right /= np.linalg.norm(right)
        up = np.cross(right, -e)
        return right, up, e

    def _draw_photo(self):
        """The photo of the face we look at: a flat picture behind the object, facing the camera."""
        sc = self.view.scene
        if sc.has_geometry("photo"):
            sc.remove_geometry("photo")
        p = self.refs.get(self._face_name()) if self.view_lock else None
        if p is None:
            return
        if p["mat"] is None:
            bg = np.array([33.0, 33.0, 38.0])
            a = self.ref_alpha
            img = (p["rgb"] * a + bg * (1 - a)).astype(np.uint8)
            m = rendering.MaterialRecord()
            m.shader = "defaultUnlit"
            m.albedo_img = o3d.geometry.Image(np.ascontiguousarray(img))
            p["mat"] = m
        right, up, back = self._view_axes(self.yaw_goal, self.pitch_goal)
        h = p["scale"]
        w = h * p["rgb"].shape[1] / p["rgb"].shape[0]
        c = -back * 2.2 + right * p["cx"] + up * p["cy"]
        pts = [c - right * w / 2 - up * h / 2, c + right * w / 2 - up * h / 2,
               c + right * w / 2 + up * h / 2, c - right * w / 2 + up * h / 2]
        quad = o3d.geometry.TriangleMesh()
        quad.vertices = o3d.utility.Vector3dVector(np.array(pts))
        quad.triangles = o3d.utility.Vector3iVector([[0, 1, 2], [0, 2, 3]])
        v0, v1 = (1, 0) if not PHOTO_FLIP else (0, 1)
        quad.triangle_uvs = o3d.utility.Vector2dVector([[0, v0], [1, v0], [1, v1], [0, v0], [1, v1], [0, v1]])
        quad.compute_vertex_normals()
        sc.add_geometry("photo", quad, p["mat"])

    def _on_mouse(self, e):
        """Left drag = move the photo of this face, Ctrl + scroll = resize it. Nothing else uses the mouse."""
        consumed = gui.Widget.EventCallbackResult.CONSUMED
        face = self._face_name()
        if not self.view_lock or face not in self.refs:
            return consumed
        T = gui.MouseEvent.Type
        p = self.refs[face]
        if e.type == T.BUTTON_DOWN and e.is_button_down(gui.MouseButton.LEFT):
            self.drag_last = (e.x, e.y)
        elif e.type == T.DRAG and self.drag_last is not None:
            wpp = 2 * self.dist * np.tan(np.radians(45.0) / 2) / max(self.view.frame.height, 1)
            p["cx"] += (e.x - self.drag_last[0]) * wpp
            p["cy"] -= (e.y - self.drag_last[1]) * wpp
            self.drag_last = (e.x, e.y)
            self._draw_photo()
        elif e.type == T.BUTTON_UP:
            self.drag_last = None
        elif e.type == T.WHEEL and e.is_modifier_down(gui.KeyModifier.CTRL):
            p["scale"] = float(np.clip(p["scale"] * (1.1 if e.wheel_dy > 0 else 1 / 1.1), 0.2, 20.0))
            self._draw_photo()
        return consumed

    def _set_opacity(self, v):
        """Make the object see-through so the reference photo behind it can be seen."""
        self.opacity = v
        c = self.mat_mesh.base_color
        self.mat_mesh.shader = "defaultLit" if v >= 0.99 else "defaultLitTransparency"
        self.mat_mesh.base_color = [c[0], c[1], c[2], float(v)]
        if self.view.scene.has_geometry("mesh"):
            self.view.scene.modify_geometry_material("mesh", self.mat_mesh)

    def _add_shape(self, kind):
        """Add the lowest-poly cube (8 vertices) or sphere (12 vertices) next to the current object."""
        if kind == "cube":
            m = o3d.geometry.TriangleMesh.create_box(1.0, 1.0, 1.0)
            m.translate((-0.5, -0.5, -0.5))
        else:
            m = o3d.geometry.TriangleMesh.create_icosahedron(radius=0.5)
        yaw, pitch = (self.yaw_goal, self.pitch_goal) if self.view_lock else (self.yaw, self.pitch)
        right, _, _ = self._view_axes(yaw, pitch)
        pos = self.target + 2.5 * right
        V0, T0 = np.asarray(self.mesh.vertices), np.asarray(self.mesh.triangles)
        V1 = np.asarray(m.vertices) + pos
        T1 = np.asarray(m.triangles) + len(V0)
        self.undo_stack.stack.append((V0.copy(), T0.copy()))
        self._set_mesh(np.vstack([V0, V1]), np.vstack([T0, T1]).astype(np.int32))
        self.graph.part_of(0)
        self.focus_i = len(np.unique(self.graph.labels)) - 1          # centre the view on the new part
        self._focus_step(0)

    def _remove_part(self):
        """Remove the part the view is centred on (always keeps one)."""
        self.graph.part_of(0)
        labels = self.graph.labels
        parts = sorted((np.nonzero(labels == k)[0] for k in np.unique(labels)), key=lambda q: q.min())
        if len(parts) < 2:
            return
        drop = parts[self.focus_i % len(parts)]
        T = np.asarray(self.mesh.triangles)
        self.undo_stack.stack.append((self.V.copy(), T.copy()))
        self._set_mesh(*remove_vertices_of(self.V, T, drop))
        self.focus_i = 0
        self._focus_step(0)

    def _rotate_photo(self):
        """Turn the photo of this face 90 degrees."""
        p = self.refs.get(self._face_name())
        if p is not None:
            p["rgb"] = np.rot90(p["rgb"]).copy()
            p["mat"] = None
            self._draw_photo()

    def _pick_low(self, N, cam, px):
        """Low poly: the facing vertex nearest to the fingertip on screen (within 80 px)."""
        uv, _ = cam.project(self.V)
        facing = ((self.V - cam.eye) * N).sum(axis=1) < 0
        d2 = ((uv - px) ** 2).sum(axis=1)
        d2[~facing] = np.inf
        i = int(np.argmin(d2))
        return i if d2[i] < 80.0 ** 2 else None

    def _set_tool(self, i):
        self.tool = TOOLS[i]
        self.tool_box.selected_index = i

    def _on_key(self, e):
        if e.type != KEY_DOWN:
            return False
        keys = [gui.KeyName.ONE, gui.KeyName.TWO, gui.KeyName.THREE, gui.KeyName.FOUR, gui.KeyName.FIVE]
        if e.key in keys:
            self._set_tool(keys.index(e.key))
        elif e.key == gui.KeyName.EQUALS:
            self.radius = min(0.8, self.radius * 1.2); self.radius_slider.double_value = self.radius
        elif e.key == gui.KeyName.MINUS:
            self.radius = max(0.05, self.radius / 1.2); self.radius_slider.double_value = self.radius
        elif e.key == gui.KeyName.U:
            self._undo()
        elif e.key == gui.KeyName.R:
            self._reset()
        elif e.key == gui.KeyName.H:
            self.hands_stab.swap()                       # left/right hand mixed up: swap them
        elif e.key == gui.KeyName.S:
            o3d.io.write_triangle_mesh(os.path.join("results", "sculpt.ply"), self.mesh)
            print("[app] saved results/sculpt.ply")
        elif self.view_lock and e.key in (gui.KeyName.LEFT, gui.KeyName.RIGHT, gui.KeyName.UP, gui.KeyName.DOWN):
            step = {gui.KeyName.LEFT: (-1, 0), gui.KeyName.RIGHT: (1, 0),
                    gui.KeyName.UP: (0, -1), gui.KeyName.DOWN: (0, 1)}[e.key]
            self._snap_step(*step)
        elif e.key == gui.KeyName.Q:
            gui.Application.instance.quit()
        else:
            return False
        return True

    # ------------------------------------------------------------------ mesh
    def _build_mesh(self, level):
        t0 = time.perf_counter()
        self.level = level
        self.mesh = cube_mesh(level)
        self.V = np.asarray(self.mesh.vertices)           # view: editing V edits the mesh
        self.ORIGINAL = self.V.copy()
        self.mirror_map = {}
        self.W = build_smoother(np.asarray(self.mesh.triangles), len(self.V))
        self.graph = EdgeGraph(np.asarray(self.mesh.triangles), len(self.V))
        self.follow_last = None
        self.spacing = 2.0 / 2 ** level
        self.stroke = None
        self.undo_stack.clear()
        self._upload_mesh()
        self.level_label.text = f"Poly level {level}: {len(self.V):,} vertices"
        self.hover_i = None
        print(f"[app] cube level {level}: {len(self.V):,} vertices ({(time.perf_counter() - t0) * 1000:.0f} ms)")
        if getattr(self, "log_file", None):
            self._refresh_mirror()
            self._open_log()

    def _upload_mesh(self):
        sc = self.view.scene
        if sc.has_geometry("mesh"):
            sc.remove_geometry("mesh")
        sc.add_geometry("mesh", self.mesh, self.mat_mesh)
        self._draw_wire()
    def _draw_wire(self):
        """Low-poly meshes: show the edges as lines and the vertices as dots (like Blender's edit mode)."""
        sc = self.view.scene
        for name in ("wire", "wire_pts"):
            if sc.has_geometry(name):
                sc.remove_geometry(name)
        n = len(self.V)
        if n > 400:
            return
        ls = o3d.geometry.LineSet.create_from_triangle_mesh(self.mesh)
        ls.paint_uniform_color([0.1, 0.1, 0.12])
        sc.add_geometry("wire", ls, self.mat_line)
        if n <= 100:
            pc = o3d.geometry.PointCloud(self.mesh.vertices)
            cols = np.tile([1.0, 0.8, 0.1], (n, 1))
            if isinstance(self.stroke, PointGrab):
                cols[self.stroke.idx] = (1.0, 0.1, 0.1)
            pc.colors = o3d.utility.Vector3dVector(cols)
            mat = rendering.MaterialRecord()
            mat.shader = "defaultUnlit"
            mat.point_size = 10 * self.window.scaling
            sc.add_geometry("wire_pts", pc, mat)

    def _undo(self):
        st = self.undo_stack.stack
        if st and isinstance(st[-1], tuple):             # a cut / removal / reset: restore the whole mesh
            self._set_mesh(*st.pop())
            return
        if self.undo_stack.undo(self.V):
            self.stroke = None
            self.mesh.compute_vertex_normals(); self._upload_mesh()

    def _reset(self):
        entry = (self.V.copy(), np.asarray(self.mesh.triangles).copy())
        self._build_mesh(self.level)                     # back to the plain cube
        self.undo_stack.stack.append(entry)              # reset can be undone

    def _set_mesh(self, V, T):
        """Replace the whole mesh (after a cut, a removal or an undo of those)."""
        m = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(np.ascontiguousarray(V, dtype=np.float64)),
                                      o3d.utility.Vector3iVector(np.ascontiguousarray(T, dtype=np.int32)))
        m.compute_vertex_normals()
        self.mesh = m
        self.V = np.asarray(self.mesh.vertices)
        self.W = build_smoother(np.asarray(self.mesh.triangles), len(self.V))
        self.graph = EdgeGraph(np.asarray(self.mesh.triangles), len(self.V))
        self.stroke, self.hover_i = None, None
        self._upload_mesh()

    # ------------------------------------------------------------------ cut tool
    def _cut_step(self, by, cam, size, g_tool, N, now):
        """Scissors (index + middle out) = dashed cut line. Hold it steady for CUT_DWELL seconds
        (the line turns from yellow to red) = cut. Moving or turning the hand restarts the count.
        After a cut, change gesture once before the next cut can start."""
        if self.cut_pending is not None:
            return None
        if TOOL_HAND not in by or g_tool != "two":
            A = self.cut_aim
            if A is not None and self.cut_miss < CUT_GRACE:
                self.cut_miss += 1                              # short unclear moment: keep the line, pause the count
                A["t0"] += now - A["t_last"]
                A["t_last"] = now
                return (A["p"], A["d"], A["frac"])
            self.cut_aim, self.cut_info = None, ""
            self.cut_ready = True                               # gesture changed: next cut allowed
            return None
        self.cut_miss = 0
        P = by[TOOL_HAND]["P"]
        tip = (P[8, :2] + P[12, :2]) / 2 * size
        d = tip - (P[5, :2] + P[9, :2]) / 2 * size          # finger direction on screen
        d = d / (np.linalg.norm(d) + 1e-9)
        if not self.cut_ready:
            self.cut_info = "open your hand once to cut again"
            return (tip, d, 0.0)
        A = self.cut_aim
        if (A is None or np.linalg.norm(tip - A["p"]) > CUT_STEADY_PX
                or np.degrees(np.arccos(np.clip(d @ A["d"], -1.0, 1.0))) > CUT_STEADY_DEG):
            self.cut_aim = A = {"p": tip.copy(), "d": d.copy(), "t0": now, "t_last": now, "frac": 0.0}
        A["t_last"] = now
        A["frac"] = min(1.0, (now - A["t0"]) / CUT_DWELL)
        self.cut_info = f"hold steady: cut in {max(0.0, CUT_DWELL - (now - A['t0'])):3.1f} s"
        if A["frac"] < 1.0:
            return (A["p"], A["d"], A["frac"])
        self.cut_aim, self.cut_ready = None, False
        hit = self._first_part_on_line(cam, A["p"], A["d"], N)
        if hit is None:
            self.cut_info = "the line does not touch a part"
            return None
        self._do_cut(cam, {"p": A["p"], "d": A["d"], "part": hit[0]})
        return None

    def _first_part_on_line(self, cam, p, d, N):
        """The front-most part touched by the screen line; also its length along the line (pixels)."""
        uv, depth = cam.project(self.V)
        facing = ((self.V - cam.eye) * N).sum(axis=1) < 0
        rel = uv - p
        perp = np.abs(rel[:, 0] * d[1] - rel[:, 1] * d[0])
        r_px = max(8.0, 1.5 * self.spacing / cam.world_per_pixel(max(self.dist - 1.0, 0.2)))
        ok = np.nonzero(facing & (depth > 0) & (perp < r_px))[0]
        if len(ok) == 0:
            return None
        part = self.graph.part_of(int(ok[np.argmin(depth[ok])]))
        along = rel[part] @ d
        return part, float(along.max() - along.min())

    def _do_cut(self, cam, L):
        t0 = time.perf_counter()
        a, b = L["p"] - 3000 * L["d"], L["p"] + 3000 * L["d"]
        origin, normal = cut_plane(cam, a, b)
        T = np.asarray(self.mesh.triangles)
        res = split_part(self.V, T, L["part"], origin, normal)
        if res is None:
            return
        self.undo_stack.stack.append((self.V.copy(), T.copy()))
        self._set_mesh(*res)
        self.graph.part_of(0)
        labels = self.graph.labels
        pieces = [np.nonzero(labels == k)[0] for k in np.unique(labels[L["part"]])]
        print(f"[cut] {len(pieces)} pieces in {(time.perf_counter() - t0) * 1000:.0f} ms")
        if len(pieces) >= 2:
            self._ask_cut(pieces)

    def _ask_cut(self, pieces):
        self.cut_pending = pieces
        em = self.window.theme.font_size
        dlg = gui.Dialog("Cut")
        lay = gui.Vert(0.5 * em, gui.Margins(em, em, em, em))
        lay.add_child(gui.Label(f"Cut into {len(pieces)} parts. What now?"))
        row = gui.Horiz(0.5 * em)
        for text, mode in (("Remove small", "small"), ("Remove big", "big"), ("Keep both", "keep"),
                           ("Cancel", "cancel")):
            btn = gui.Button(text)
            btn.set_on_clicked(lambda m=mode: self._finish_cut(m))
            row.add_child(btn)
        lay.add_child(row)
        dlg.add_child(lay)
        self.window.show_dialog(dlg)

    def _finish_cut(self, mode):
        self.window.close_dialog()
        pieces, self.cut_pending = self.cut_pending, None
        if mode == "cancel":                             # undo the cut itself
            st = self.undo_stack.stack
            if st and isinstance(st[-1], tuple):
                self._set_mesh(*st.pop())
            return
        if mode == "keep" or not pieces:
            return
        T = np.asarray(self.mesh.triangles)
        def vol(idx):                                    # volume of a piece (size used to pick small / big)
            mask = np.zeros(len(self.V), bool); mask[idx] = True
            t = T[mask[T[:, 0]]]
            a, b, c = self.V[t[:, 0]], self.V[t[:, 1]], self.V[t[:, 2]]
            return abs(float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum()) / 6)
        drop = (min if mode == "small" else max)(pieces, key=vol)
        self.undo_stack.stack.append((self.V.copy(), T.copy()))
        self._set_mesh(*remove_vertices_of(self.V, T, drop))

    # ------------------------------------------------------------------ position tool
    def _position_step(self, by, cam, size, g_tool, N):
        """Open right hand over a part = yellow outline. Fist = hold it (red outline) and move it
        flat on the screen. Open the hand = drop it. Returns (part vertices, holding) or None."""
        if self.stroke is not None and self.stroke.tool != "position":
            self.stroke = None
        if TOOL_HAND not in by:
            self.stroke = None
            return None
        P = by[TOOL_HAND]["P"]
        palm = P[[0, 5, 9, 13, 17], :2].mean(axis=0) * size          # palm centre on screen
        held = by[TOOL_HAND]["held"]
        if self.stroke is None:
            i = pick(self.V, N, cam, palm, self.spacing * 6)
            if i is None:
                return None
            if g_tool != "fist":
                return (self.graph.part_of(i), False)                   # hover: yellow
            self.undo_stack.save(self.V)
            self.stroke = PartMove(self.V, N, self.graph, i)            # fist: hold the part
            self.anchor_px = palm.copy()
        if g_tool != "fist" and not held:
            self.stroke = None                                          # hand opened: drop the part
            return None
        if not held:
            depth = float(np.linalg.norm(self.stroke.start.mean(axis=0) - cam.position))
            d = (palm - self.anchor_px) * cam.world_per_pixel(depth)
            self.stroke.apply(self.V, N, self.W, cam.right * d[0] - cam.up * d[1], 0.0)
            self._upload_mesh()
        return (self.stroke.idx, True)                                  # holding: red

    def _draw_outline(self, cam, outline):
        sc = self.view.scene
        if sc.has_geometry("outline"):
            sc.remove_geometry("outline")
        if outline is None:
            return
        part, holding = outline
        edges = silhouette(self.graph, self.V, part, cam.eye)
        if len(edges) == 0:
            return
        used, lines = np.unique(edges, return_inverse=True)
        pts = self.V[used]
        to_eye = cam.position - pts
        pts = pts + 0.02 * to_eye / np.linalg.norm(to_eye, axis=1, keepdims=True)   # lift lines off the surface
        ls = o3d.geometry.LineSet()
        ls.points = o3d.utility.Vector3dVector(pts)
        ls.lines = o3d.utility.Vector2iVector(lines.reshape(-1, 2))
        ls.paint_uniform_color([0.95, 0.15, 0.15] if holding else [1.0, 0.85, 0.1])
        sc.add_geometry("outline", ls, self.mat_line)

    def _draw_cut_line(self, cam, line):
        sc = self.view.scene
        if sc.has_geometry("cutline"):
            sc.remove_geometry("cutline")
        if line is None:
            return
        p, d, frac = line                                 # frac: 0 = just aimed (yellow) ... 1 = cut (red)
        depth = max(0.4, self.dist - 2.0)                 # just in front of the object, like the hand
        ts = np.arange(-1500, 1500, 24.0)
        pts = []
        for t in ts:                                      # dashes: 14 px line, 10 px gap
            pts += [cam.point_at(p + t * d, depth), cam.point_at(p + (t + 14) * d, depth)]
        ls = o3d.geometry.LineSet()
        ls.points = o3d.utility.Vector3dVector(np.array(pts))
        ls.lines = o3d.utility.Vector2iVector([[k, k + 1] for k in range(0, len(pts), 2)])
        ls.paint_uniform_color((np.array([1.0, 0.85, 0.1]) * (1 - frac) + np.array([0.95, 0.15, 0.15]) * frac).tolist())
        sc.add_geometry("cutline", ls, self.mat_line)

    def _open_log(self):
        if self.log_file:
            self.log_file.close()
        path = os.path.join("results", f"app_log_{len(self.V)}.csv")
        self.log_file = open(path, "w", newline="")
        self.log = csv.writer(self.log_file)
        self.log.writerow(["t", "frame_age_ms", "track_ms", "stabilize_ms", "gesture_ms", "pick_ms", "edit_ms",
                           "normals_ms", "upload_ms", "main_ms", "fps", "vertices", "hands",
                           "tool_gesture", "hold_gesture", "tool", "edited_vertices",
                           "tool_held", "hold_held", "pinch_ratio", "stroke_start_ms", "follow_radius"])
        self.t_start = time.perf_counter()
        print(f"[app] logging to {path}")

    # ------------------------------------------------------------------ tracking thread
    def _track_loop(self):
        rot = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}
        while self.running:
            ok, frame, t_cap = self.cap.read_timed()
            if not ok or frame is None:
                continue
            if args.rotate:
                frame = cv2.rotate(frame, rot[args.rotate])
            if not args.no_flip:
                frame = cv2.flip(frame, 1)
            h, wd = frame.shape[:2]
            if wd > args.track_width:
                frame = cv2.resize(frame, (args.track_width, int(h * args.track_width / wd)))
            t0 = time.perf_counter()
            hands = self.tracker.track(frame)
            track_ms = (time.perf_counter() - t0) * 1000
            small = cv2.resize(frame, (320, 240))
            for hd in hands:
                draw(small, hd, None, (0, 220, 0) if hd["label"] == TOOL_HAND else (255, 160, 0))
            pip = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
            with self.lock:
                self.latest = (hands, pip, t_cap, track_ms)
                post = not self.pending
                self.pending = True
            if post:
                gui.Application.instance.post_to_main_thread(self.window, self._on_frame)

    # ------------------------------------------------------------------ main update (UI thread)
    def _on_frame(self):
        with self.lock:
            hands, pip, t_cap, track_ms = self.latest
            self.pending = False
        if not self.running:
            return
        t0 = time.perf_counter()
        fr = self.view.frame
        if fr.width < 10:
            return
        cam = GLCamera(self.view.scene.camera.get_view_matrix(),
                       self.view.scene.camera.get_projection_matrix(), fr.width, fr.height)
        size = np.array([fr.width, fr.height], float)

        ts = time.perf_counter()
        steady = self.hands_stab.update(hands, t0)      # {role: (filtered P, held)}
        stabilize_ms = (time.perf_counter() - ts) * 1000
        by = {role: {"P": P, "held": held} for role, (P, held) in steady.items()}
        tg = time.perf_counter()
        g_tool = g_hold = "none"
        pr = float("nan")
        if TOOL_HAND in by:
            s = self.stable[TOOL_HAND]; g_tool = s.update(self._gesture(by[TOOL_HAND]["P"], TOOL_HAND, s))
            pr = pinch_ratio(by[TOOL_HAND]["P"])
        else:
            self.stable[TOOL_HAND].update("neutral")
        if HOLD_HAND in by:
            s = self.stable[HOLD_HAND]; g_hold = s.update(self._gesture(by[HOLD_HAND]["P"], HOLD_HAND, s))
            if t0 < self.left_pause_until:
                g_hold = "pause"                              # hands-free time after a focus slide
        t1 = time.perf_counter()

        # ---- HOLD hand: fist = rotate ONLY, L = zoom (move right = bigger, left = smaller)
        if HOLD_HAND in by and g_hold == "fist":
            wpos = by[HOLD_HAND]["P"][0, :2] * size
            if self.view_lock:                                    # snap to the next face
                if self.swipe is None or t0 - self.swipe[2] > SWIPE_TIME:
                    self.swipe = (wpos[0], wpos[1], t0)
                else:
                    dx, dy = wpos[0] - self.swipe[0], wpos[1] - self.swipe[1]
                    if max(abs(dx), abs(dy)) > SWIPE_DIST * size[0]:
                        self._snap_step(dx, dy)
                        self.swipe, self.left_pause_until = None, t0 + SNAP_PAUSE
            elif self.hold_prev is not None:
                d = wpos - self.hold_prev
                self.yaw -= d[0] * 0.006; self.pitch += d[1] * 0.006
                self._apply_camera()
            self.hold_prev = wpos
        else:
            self.hold_prev = None
            self.swipe = None
        if HOLD_HAND in by and g_hold == "L":
            x = float(by[HOLD_HAND]["P"][0, 0])                  # wrist x, 0 = left edge, 1 = right edge
            if self.zoom_anchor is None:
                self.zoom_anchor = (x, self.dist)                 # zoom starts: remember hand position and view
            x0, d0 = self.zoom_anchor
            dx = x - x0
            if abs(dx) > ZOOM_DEADZONE:
                dx -= np.sign(dx) * ZOOM_DEADZONE
                self.dist = d0 * float(np.exp(-ZOOM_GAIN * dx))   # right -> camera nearer -> object bigger
                self._apply_camera()
        else:
            self.zoom_anchor = None
        # blade (flat vertical hand) + quick slide: right = next part, left = previous part
        if HOLD_HAND in by and g_hold == "blade":
            x = float(by[HOLD_HAND]["P"][0, 0])
            if self.slide is None or t0 - self.slide[1] > SLIDE_TIME:
                self.slide = (x, t0)                          # (re)start measuring the slide
            elif abs(x - self.slide[0]) > SLIDE_DIST:
                self._focus_step(1 if x > self.slide[0] else -1)
                self.slide, self.left_pause_until = None, t0 + FOCUS_PAUSE
        else:
            self.slide = None
        if np.linalg.norm(self.target_goal - self.target) > 1e-4:   # glide smoothly to the new centre
            self.target = self.target + 0.25 * (self.target_goal - self.target)
            self._apply_camera()
        if self.view_lock and (abs(self.yaw_goal - self.yaw) > 1e-3 or abs(self.pitch_goal - self.pitch) > 1e-3):
            self.yaw += 0.35 * (self.yaw_goal - self.yaw)
            self.pitch += 0.35 * (self.pitch_goal - self.pitch)
            self._apply_camera()
        cam = GLCamera(self.view.scene.camera.get_view_matrix(),
                       self.view.scene.camera.get_projection_matrix(), fr.width, fr.height)

        # ---- TOOL hand: telephone = next tool (once per gesture)
        if g_tool == "telephone" and self.last_tool_g != "telephone":
            self._set_tool((TOOLS.index(self.tool) + 1) % len(TOOLS))
        self.last_tool_g = g_tool

        # ---- TOOL hand: cursor, then sculpt while pinching
        pick_ms = edit_ms = normals_ms = upload_ms = start_ms = 0.0
        edited = 0
        N = np.asarray(self.mesh.vertex_normals)
        cursor_pt = None
        cut_line = self._cut_step(by, cam, size, g_tool, N, t0) if self.tool == "cut" else None
        outline = self._position_step(by, cam, size, g_tool, N) if self.tool == "position" else None
        if TOOL_HAND in by and self.tool not in ("cut", "position"):
            P = by[TOOL_HAND]["P"]
            px = (P[4, :2] + P[8, :2]) / 2 * size      # point between thumb and index tips (already filtered)
            hs = hand_size(P)
            tp = time.perf_counter()
            i = self._pick_low(N, cam, px) if len(self.V) <= LOW_POLY_MAX else pick(self.V, N, cam, px, self.spacing)
            pick_ms = (time.perf_counter() - tp) * 1000
            if self.stroke is None and g_tool == "pinch" and i is not None:
                self.undo_stack.save(self.V)
                ts0 = time.perf_counter()
                self.stroke = self._new_stroke(i, N)
                self.mstroke = None
                start_ms = (time.perf_counter() - ts0) * 1000
                self.anchor_px, self.anchor_size = px.copy(), hs
                self.still_ref, self.still_since = px.copy(), t0
            if self.stroke is not None and g_tool != "pinch":
                if self.stroke.tool == "grab":
                    self.follow_last = self.stroke.radius      # kept if "Reset follow on release" is off
                self.stroke = None
            if self.stroke is not None and by[TOOL_HAND]["held"]:
                cursor_pt = self.stroke.centre             # hand briefly lost: keep the stroke, edit nothing
            elif self.stroke is not None:
                te = time.perf_counter()
                self.stroke.follow(self.V, N, i)
                if self.mstroke is not None:
                    self.mstroke.follow(self.V, N, self._mirror_index(i) if i is not None else None)
                depth = float(np.linalg.norm(self.stroke.centre - cam.position))
                d = (px - self.anchor_px) * cam.world_per_pixel(depth)
                move = cam.right * d[0] - cam.up * d[1]
                ratio = hs / self.anchor_size - 1.0
                if abs(ratio) > 0.08 and self.stroke.tool != "position" and not self.view_lock:  # dead zone; position = flat on screen only                          
                    move = move + cam.back * (ratio - np.sign(ratio) * 0.08) * 1.0
                move = move * np.array(self.axis_on, float)          # locked axes cannot move
                if np.linalg.norm(px - self.still_ref) > STILL_PX:
                    self.still_ref, self.still_since = px.copy(), t0     # the pinch moved: restart the wait
                dt = min(0.1, t0 - self.last_t)
                if self.stroke.tool == "grab":
                    if t0 - self.still_since < GROW_DELAY:
                        dt = 0.0                                          # no widening while moving or just started
                    else:
                        dt *= GROW_SLOW   
                if isinstance(self.stroke, PointGrab) and not self.stroke.behind and t0 - self.still_since >= SELECT_HOLD:
                    uv, _ = cam.project(self.V)
                    c = uv[self.stroke.idx[0]]
                    near = np.nonzero(((uv - c) ** 2).sum(axis=1) < 25.0 ** 2)[0]     # same spot on screen = in line behind it
                    self.stroke.add(self.V, near)
                    self.stroke.behind = True                                # after holding still: widen slowly
                edited = len(self.stroke.apply(self.V, N, self.W, move, dt))
                if self.mirror_on:
                    self._symmetrize()
                if self.mstroke is not None:                          # mirrored stroke
                    mm = move.copy(); mm[self.mirror_axis] *= -1
                    self.mstroke.apply(self.V, N, self.W, mm, dt)
                edit_ms = (time.perf_counter() - te) * 1000
                tn = time.perf_counter()
                if self.stroke.tool != "position":                 # moving a part does not change its normals
                    self.mesh.compute_vertex_normals()
                normals_ms = (time.perf_counter() - tn) * 1000
                tu = time.perf_counter(); self._upload_mesh(); upload_ms = (time.perf_counter() - tu) * 1000
                cursor_pt = self.stroke.centre + (move if self.stroke.tool in ("grab", "position") else 0)
            elif i is not None:
                cursor_pt = self.V[i]
                self.hover_i = i
        elif self.tool != "position":
            self.stroke = None

        ex_times = self.runner.work(self, cam, t0) if self.runner else None        # exp4: automatic edits
        self._draw_cursor(cursor_pt, N)
        self._draw_cut_line(cam, cut_line)
        self._draw_outline(cam, outline)
        self._draw_hands(by, cam, size)
        self.pip.update_image(o3d.geometry.Image(np.ascontiguousarray(pip)))

        t_end = time.perf_counter()
        self.fps = 0.9 * self.fps + 0.1 / max(t_end - self.last_t, 1e-6)
        self.last_t = t_end
        age = (t_end - t_cap) * 1000
        main_ms = (t_end - t0) * 1000
        held = "".join(k[0] for k, v in by.items() if v["held"]) or "-"
        self.stats.text = (f"FPS {self.fps:4.1f}   delay {age:5.1f}\n"
                           f"pinch {pr:4.2f} (on<{PINCH_ON} off>{PINCH_OFF})  held {held}\n"
                           f"MediaPipe labels swapped: {'yes' if self.hands_stab.labels_swapped() else 'no'}"
                           f"   thumb rule: {'flipped' if self.hands_stab.thumb_rule_flipped() else 'normal'}\n"
                           f"left: {g_hold}   right: {g_tool}\n"
                           f"{self.cut_info + chr(10) if self.tool == 'cut' and self.cut_info else ''}"
                           f"focus part {self.focus_i + 1}/{getattr(self, 'focus_count', 1)}"
                           f"{f'   left hand free {self.left_pause_until - t0:3.1f} s' if t0 < self.left_pause_until else ''}\n"
                           f"track {track_ms:5.1f}  pick {pick_ms:4.1f}\n"
                           f"edit {edit_ms:5.1f}  normals {normals_ms:4.1f}\n"
                           f"upload {upload_ms:4.1f}  tool {self.tool}\n"
                           f"follow radius {(self.stroke.radius if self.stroke is not None else self.radius):4.2f}  start {start_ms:5.1f}")
        if self.runner:
            self.stats.text = (self.runner.log(self, by, g_tool, g_hold, t0, age, track_ms, main_ms, ex_times, len(hands))
                               + "\n\n" + self.stats.text)
        self.log.writerow([round(t_end - self.t_start, 3), round(age, 2), round(track_ms, 2),
                           round(stabilize_ms, 2), round((t1 - tg) * 1000, 2), round(pick_ms, 2), round(edit_ms, 2),
                           round(normals_ms, 2), round(upload_ms, 2), round(main_ms, 2), round(self.fps, 1),
                           len(self.V), len(hands), g_tool, g_hold, self.tool, edited,
                           int(by.get(TOOL_HAND, {}).get("held", False)), int(by.get(HOLD_HAND, {}).get("held", False)),
                           round(pr, 3), round(start_ms, 2),
                           round(self.stroke.radius if self.stroke is not None else 0.0, 3)])

    def _draw_cursor(self, pt, N):
        sc = self.view.scene
        for name in ("cursor", "ring"):
            if sc.has_geometry(name):
                sc.remove_geometry(name)
        if pt is None:
            return
        dot = o3d.geometry.TriangleMesh.create_sphere(radius=0.03, resolution=8)
        dot.translate(pt)
        sc.add_geometry("cursor", dot, self.mat_dot)
        n = (self.stroke.normal if self.stroke is not None else N[int(np.argmin(((self.V - pt) ** 2).sum(1)))])
        a = np.cross(n, [0, 0, 1.0]) if abs(n[2]) < 0.9 else np.cross(n, [1.0, 0, 0])
        a /= np.linalg.norm(a); b = np.cross(n, a)
        ang = np.linspace(0, 2 * np.pi, 40, endpoint=False)
        ring = o3d.geometry.LineSet()
        r = self.stroke.radius if self.stroke is not None else self.radius     # grab: ring grows with the follow area
        if self.stroke is None and self.tool == "position" and getattr(self, "hover_i", None) is not None:
            r = part_radius(self.V[self.graph.part_of(self.hover_i)])         # position: ring shows the whole part
        ring.points = o3d.utility.Vector3dVector(pt + r * (np.cos(ang)[:, None] * a + np.sin(ang)[:, None] * b) + 0.01 * n)
        ring.lines = o3d.utility.Vector2iVector([[k, (k + 1) % 40] for k in range(40)])
        ring.paint_uniform_color([0.95, 0.15, 0.15])
        sc.add_geometry("ring", ring, self.mat_line)

    def _draw_hands(self, by, cam, size):
        """Hand skeleton as 3D lines on a plane just in front of the object."""
        sc = self.view.scene
        depth = max(0.4, self.dist - 2.0)
        for label, colour in ((TOOL_HAND, [0.2, 0.9, 0.2]), (HOLD_HAND, [1.0, 0.65, 0.1])):
            name = "hand_" + label
            if sc.has_geometry(name):
                sc.remove_geometry(name)
            if label not in by:
                continue
            P = by[label]["P"]
            pts = np.array([cam.point_at(P[k, :2] * size, depth - 0.5 * P[k, 2]) for k in range(21)])
            ls = o3d.geometry.LineSet()
            ls.points = o3d.utility.Vector3dVector(pts)
            ls.lines = o3d.utility.Vector2iVector(CONNECTIONS)
            ls.paint_uniform_color(colour)
            sc.add_geometry(name, ls, self.mat_line)

    def _gesture(self, P, side, s):
        """The trained classifier (Experiment 1) if there is one, otherwise the geometric rules."""
        if self.model is not None:
            return self.model.predict(P, side)
        return classify(P, side == TOOL_HAND and s.current == "pinch", s.current)

    def _on_close(self):
        if self.runner:
            self.runner.finish()
        self.running = False
        self.thread.join(timeout=2.0)
        self.cap.release()
        if self.log_file:
            self.log_file.close()
        print("[app] closed, timing log saved in results/")
        return True


if __name__ == "__main__":
    App()
    gui.Application.instance.run()
