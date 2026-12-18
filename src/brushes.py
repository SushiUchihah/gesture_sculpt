"""
brushes.py - surface picking and sculpting brushes (numpy only).

V : (n, 3) vertex positions, edited IN PLACE      N : (n, 3) vertex normals
W : sparse neighbour-average matrix from build_smoother()

Changes from v1 (why sculpting felt "off"):
  * falloff now has a SOFTNESS setting (0 = hard stamp, 1 = very soft dome);
  * push / pull / smooth / flatten FOLLOW the cursor during a stroke
    (v1 kept working on the spot where the pinch started);
  * vertices on the far side of the object are never affected
    (only those whose normal faces the same way as the brush);
  * push / pull move along the brush direction, so the surface stays even.
"""
import numpy as np
from scipy import sparse

TOOLS = ["grab", "smooth", "flatten", "position", "cut"]


def build_smoother(triangles, n):
    T = np.asarray(triangles)
    a, b, c = T[:, 0], T[:, 1], T[:, 2]
    rows = np.concatenate([a, b, c, b, c, a])
    cols = np.concatenate([b, c, a, a, b, c])
    A = sparse.coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n)).tocsr()
    A.data[:] = 1.0
    deg = np.asarray(A.sum(axis=1)).ravel()
    deg[deg == 0] = 1.0
    return sparse.diags(1.0 / deg).dot(A).tocsr()


def falloff(V, N, centre, normal, radius, softness):
    """
    Weight 1 inside the hard core, then a smooth cosine curve down to 0 at the radius.
    softness 0 -> core = whole brush (hard edge); softness 1 -> no core (soft dome).
    """
    d = np.sqrt(((V - centre) ** 2).sum(axis=1))
    idx = np.nonzero((d < radius) & (N @ normal > -0.1))[0]
    core = radius * (1.0 - softness)
    t = np.clip((d[idx] - core) / max(radius - core, 1e-9), 0.0, 1.0)
    w = 0.5 * (1.0 + np.cos(np.pi * t))
    return idx, w


# ---------------------------------------------------------------- camera / picking
class GLCamera:
    """The 3D view's camera, from Open3D's OpenGL view and projection matrices."""

    def __init__(self, view, proj, width, height):
        self.V, self.P = np.asarray(view), np.asarray(proj)
        self.w, self.h = float(width), float(height)
        inv = np.linalg.inv(self.V)
        self.position = inv[:3, 3]
        self.right, self.up, self.back = inv[:3, 0], inv[:3, 1], inv[:3, 2]
        self.ortho = abs(self.P[3, 3]) > 0.5                          # orthographic camera: no perspective
        self.eye = self.position + 1e6 * self.back if self.ortho else self.position   # "far eye" for facing tests

    def project(self, X):
        """World points -> (pixel x, pixel y), depth in front of the camera."""
        C = X @ self.V[:3, :3].T + self.V[:3, 3]
        depth = -C[:, 2]
        clip = C @ self.P[:3, :3].T + self.P[:3, 3]
        wc = np.ones(len(C)) if self.ortho else -C[:, 2]
        ndc = clip[:, :2] / np.maximum(wc, 1e-9)[:, None]
        px = (ndc[:, 0] + 1) * 0.5 * self.w
        py = (1 - ndc[:, 1]) * 0.5 * self.h
        return np.stack([px, py], 1), depth

    def world_per_pixel(self, depth):
        if self.ortho:
            return 2.0 / (self.P[1, 1] * self.h)
        return 2.0 * depth / (self.P[1, 1] * self.h)

    def point_at(self, px, depth):
        """The world point under pixel px at a given depth (used for the hand skeleton)."""
        x = (2 * px[0] / self.w - 1) / self.P[0, 0]
        y = (1 - 2 * px[1] / self.h) / self.P[1, 1]
        if self.ortho:
            return self.position + x * self.right + y * self.up - depth * self.back
        return self.position + depth * (x * self.right + y * self.up - self.back)


def pick(V, N, cam, cursor_px, spacing):
    """
    Index of the front-most vertex under the cursor, or None.
    The search radius adapts to the mesh density (spacing = average edge length).
    """
    uv, depth = cam.project(V)
    facing = ((V - cam.eye) * N).sum(axis=1) < 0
    d2 = ((uv - cursor_px) ** 2).sum(axis=1)
    near_depth = float(np.linalg.norm(cam.position)) - 1.0
    r_px = max(8.0, 1.5 * spacing / cam.world_per_pixel(max(near_depth, 0.2)))
    ok = np.nonzero(facing & (depth > 0) & (d2 < r_px * r_px))[0]
    if len(ok) == 0:
        return None
    return int(ok[np.argmin(depth[ok] + 1e-3 * np.sqrt(d2[ok]))])


# ---------------------------------------------------------------- brushes
class Stroke:
    """One stroke: from pinch closed to pinch open."""

    def __init__(self, tool, V, N, i, radius, softness, smooth_strength):
        self.tool, self.radius, self.soft, self.smooth = tool, radius, softness, smooth_strength
        self.centre, self.normal = V[i].copy(), N[i].copy()
        self.idx, self.w = falloff(V, N, self.centre, self.normal, radius, softness)
        self.start = V[self.idx].copy()          # grab: original positions
        self.held = 0.0

    def follow(self, V, N, i):
        """Move the brush to vertex i (all tools except grab)."""
        if self.tool != "grab" and i is not None:
            self.centre, self.normal = V[i].copy(), N[i].copy()

    def apply(self, V, N, W, move_world, dt):
        if self.tool == "grab":
            V[self.idx] = self.start + self.w[:, None] * move_world[None, :]
            return self.idx
        idx, w = falloff(V, N, self.centre, self.normal, self.radius, self.soft)
        self.held += dt
        if self.tool in ("pull", "push"):
            sign = 1.0 if self.tool == "pull" else -1.0
            speed = 0.6 * self.radius * min(3.0, 1.0 + 2.0 * self.held)   # longer hold = stronger
            V[idx] += sign * self.normal[None, :] * (speed * dt * w)[:, None]
        elif self.tool == "smooth":
            rate = 2.0 + 18.0 * self.smooth                                  # per second
            target = W[idx].dot(V)
            V[idx] += (target - V[idx]) * np.minimum(1.0, rate * dt * w)[:, None]
        elif self.tool == "flatten":
            d = (V[idx] - self.centre) @ self.normal
            V[idx] -= self.normal[None, :] * (d * np.minimum(1.0, 6.0 * dt * w))[:, None]
        return idx


class Undo:
    def __init__(self, limit=20):
        self.stack, self.limit = [], limit

    def save(self, V):
        self.stack.append(V.copy())
        if len(self.stack) > self.limit:
            self.stack.pop(0)

    def undo(self, V):
        if self.stack and len(self.stack[-1]) == len(V):
            V[:] = self.stack.pop()
            return True
        return False

    def clear(self):
        self.stack.clear()

    

# ---------------------------------------------------------------- grab with follow-through
from scipy.sparse.csgraph import dijkstra

FOLLOW_MAX = 3.0       # largest follow radius (cube edge = 2): reaches the whole face and its corners


class EdgeGraph:
    """Mesh edges, for distances measured ALONG the surface (so only connected surface follows)."""

    def __init__(self, triangles, n):
        T = np.asarray(triangles)
        e = np.unique(np.sort(np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), axis=1), axis=0)
        self.i, self.j, self.n = e[:, 0], e[:, 1], n
        self.T, self.ev, self.ef = T, None, None             # triangles; edge -> its two faces (for outlines)

        self.labels = None                                   # part number of every vertex (computed on demand)

    def part_of(self, i):
        """All vertices of the part (connected piece of mesh) that vertex i belongs to."""
        if self.labels is None:
            from scipy.sparse.csgraph import connected_components
            A = sparse.coo_matrix((np.ones(len(self.i)), (self.i, self.j)), shape=(self.n, self.n))
            _, self.labels = connected_components(A, directed=False)
        return np.nonzero(self.labels == self.labels[i])[0]

    def distances(self, V, source, limit):
        """Surface distance from vertex `source` to every vertex closer than `limit`."""
        w = np.linalg.norm(V[self.i] - V[self.j], axis=1)
        G = sparse.coo_matrix((w, (self.i, self.j)), shape=(self.n, self.n)).tocsr()
        d = dijkstra(G, directed=False, indices=source, limit=limit)
        idx = np.nonzero(np.isfinite(d))[0]
        return idx, d[idx]


class FollowGrab:
    """
    Grab whose influence GROWS while the pinch is held:
      radius R = start radius + follow_speed * hold time   (capped at FOLLOW_MAX)
      weight  = smooth cosine falloff of the SURFACE distance / R, shaped by stiffness
                (stiffness 1 = neighbours follow almost fully, 0 = only the centre follows)
      the weight field is lightly smoothed over the mesh, so no spike can form.
    Every vertex moves from its position at the start of the stroke, so the region
    catches up smoothly as R grows, even if the hand stays still.
    """
    tool = "grab"

    def __init__(self, V, N, W, graph, i, r_start, softness, speed, stiffness):
        self.centre, self.normal = V[i].copy(), N[i].copy()
        self.idx, self.dg = graph.distances(V, i, FOLLOW_MAX)
        self.start = V[self.idx].copy()
        self.Wc = W[self.idx][:, self.idx].tocsr()          # neighbour averaging inside the region
        self.c = int(np.argmin(self.dg))                     # the grabbed vertex inside idx
        self.radius = max(r_start, 1e-3)
        self.soft, self.speed, self.power = softness, speed, 2.0 - 1.7 * stiffness
        self.edited = 0

    def follow(self, V, N, i):
        pass                                                 # grab stays on the grabbed point

    def apply(self, V, N, W, move_world, dt):
        self.radius = min(FOLLOW_MAX, self.radius + self.speed * dt)
        R = self.radius
        core = R * (1.0 - self.soft)
        t = np.clip((self.dg - core) / max(R - core, 1e-9), 0.0, 1.0)
        w = (0.5 * (1.0 + np.cos(np.pi * t))) ** self.power
        for _ in range(2):                                   # light smoothing of the weights: no spikes
            w = 0.5 * w + 0.5 * (self.Wc @ w)
        w /= max(w[self.c], 1e-9)                            # the grabbed point still follows the hand exactly
        V[self.idx] = self.start + w[:, None] * move_world[None, :]
        moved = w > 1e-4
        self.edited = int(moved.sum())
        return self.idx[moved]

def silhouette(graph, V, part_vidx, eye):
    """Outline edges of a part as seen from `eye`: edges between a front-facing and a back-facing triangle."""
    T = graph.T
    if graph.ev is None:                                     # once per mesh: which two faces share each edge
        e = np.sort(np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), axis=1)
        f = np.tile(np.arange(len(T)), 3)
        order = np.argsort(e[:, 0] * graph.n + e[:, 1], kind="stable")
        e, f = e[order], f[order]
        same = np.nonzero((e[1:] == e[:-1]).all(axis=1))[0]
        graph.ev, graph.ef = e[same], np.stack([f[same], f[same + 1]], axis=1)
    a = V[T[:, 0]]
    front = (np.cross(V[T[:, 1]] - a, V[T[:, 2]] - a) * (a - eye)).sum(axis=1) < 0
    mask = np.zeros(len(V), bool)
    mask[part_vidx] = True
    sil = mask[graph.ev[:, 0]] & (front[graph.ef[:, 0]] != front[graph.ef[:, 1]])
    return graph.ev[sil]
    

class PartMove:
    """Position tool: moves the whole part under the cursor, flat on the screen (no depth)."""
    tool = "position"

    def __init__(self, V, N, graph, i):
        self.idx = graph.part_of(i)
        self.start = V[self.idx].copy()
        self.centre, self.normal = V[i].copy(), N[i].copy()
        self.radius = part_radius(self.start)
        self.edited = 0

    def follow(self, V, N, i):
        pass

    def apply(self, V, N, W, move_world, dt):
        V[self.idx] = self.start + move_world[None, :]
        self.edited = len(self.idx)
        return self.idx


def part_radius(P):
    """Radius of a sphere around the part (for the preview ring)."""
    return float(np.linalg.norm(P - P.mean(axis=0), axis=1).max())

class PointGrab:
    """Low-poly grab: only the picked vertex (and the ones selected behind it) move. No neighbours follow."""
    tool = "grab"

    def __init__(self, V, N, i):
        self.centre, self.normal = V[i].copy(), N[i].copy()
        self.idx = np.array([i])
        self.start = V[self.idx].copy()
        self.last = np.zeros(3)
        self.behind = False
        self.radius = 0.08
        self.edited = 0

    def add(self, V, extra):
        """Add more vertices to the selection; they start from where they are now, so nothing jumps."""
        new = np.setdiff1d(extra, self.idx)
        if len(new):
            self.start = np.concatenate([self.start, V[new] - self.last[None, :]])
            self.idx = np.concatenate([self.idx, new])

    def follow(self, V, N, i):
        pass

    def apply(self, V, N, W, move_world, dt):
        self.last = move_world.copy()
        V[self.idx] = self.start + move_world[None, :]
        self.edited = len(self.idx)
        return self.idx