"""
cut.py - cut one part of the mesh with a plane that goes STRAIGHT INTO THE SCREEN.

The user draws a line on the screen (scissors gesture). The cut plane contains that line
and the viewing direction, so the knife only moves in the screen's x / y; to cut from
another side, rotate the view first. Only the part chosen by the caller is cut.
The opening is closed with a flat cap on both new pieces, so each piece stays solid.
"""
import numpy as np


def cut_plane(cam, a_px, b_px):
    """Plane through the camera and the screen line a-b: (point on plane, unit normal)."""
    ra = cam.point_at(np.asarray(a_px, float), 1.0) - cam.position
    rb = cam.point_at(np.asarray(b_px, float), 1.0) - cam.position
    n = np.cross(ra, rb)
    return cam.position.copy(), n / (np.linalg.norm(n) + 1e-12)


def split_part(V, T, part_vidx, origin, normal):
    """
    Split the triangles of one part along the plane.
    Returns (V2, T2) with the two sides no longer connected (and capped), or None if the
    plane does not cross the part.
    """
    V = np.asarray(V, float)
    T = np.asarray(T)
    in_part = np.zeros(len(V), bool)
    in_part[part_vidx] = True
    d = (V - origin) @ normal
    d[np.abs(d) < 1e-9] = 1e-9                         # no vertex exactly on the plane
    pos = d[T] > 0
    crossing = in_part[T[:, 0]] & pos.any(1) & ~pos.all(1)
    if not crossing.any():
        return None

    newV = [V]
    n_new = [len(V)]
    edge = {}                                          # sorted edge -> (index on - side, index on + side)

    def edge_point(a, b):
        k = (a, b) if a < b else (b, a)
        if k not in edge:
            t = d[a] / (d[a] - d[b])
            p = V[a] + t * (V[b] - V[a])
            newV.append(np.vstack([p, p]))
            edge[k] = (n_new[0], n_new[0] + 1)
            n_new[0] += 2
        return edge[k], k

    tris = [T[~crossing]]
    extra, segments = [], []
    for tri in T[crossing]:
        s = d[tri] > 0
        lone = next(k for k in range(3) if s[k] != s[(k + 1) % 3] and s[k] != s[(k + 2) % 3])
        a, b, c = tri[lone], tri[(lone + 1) % 3], tri[(lone + 2) % 3]
        (eab, kab), (eac, kac) = edge_point(a, b), edge_point(a, c)
        la = 1 if s[lone] else 0                       # side of the lone vertex (0 = -, 1 = +)
        lo = 1 - la
        extra += [[a, eab[la], eac[la]], [eab[lo], b, c], [eab[lo], c, eac[lo]]]
        segments.append((kab, kac))

    # ---- caps: join the cut segments into closed loops and fill each loop on both sides
    nbr = {}
    for k1, k2 in segments:
        nbr.setdefault(k1, []).append(k2)
        nbr.setdefault(k2, []).append(k1)
    seen = set()
    allV = np.vstack(newV)
    caps_v = []
    for start in nbr:
        if start in seen:
            continue
        loop, prev, cur = [start], None, start
        seen.add(start)
        while True:
            nxt = [k for k in nbr[cur] if k != prev and k not in seen]
            if not nxt:
                break
            prev, cur = cur, nxt[0]
            loop.append(cur)
            seen.add(cur)
        if len(loop) < 3:
            continue
        pts = allV[[edge[k][0] for k in loop]]
        centre = pts.mean(axis=0)
        for side, want in ((0, normal), (1, -normal)):  # - side's cap faces +normal, + side's faces -normal
            ci = n_new[0] + len(caps_v)
            caps_v.append(centre)
            ids = [edge[k][side] for k in loop]
            for m in range(len(ids)):
                p, q = ids[m], ids[(m + 1) % len(ids)]
                face = np.cross(allV[p] - centre, allV[q] - centre)
                extra.append([ci, p, q] if face @ want >= 0 else [ci, q, p])

    V2 = np.vstack([allV] + ([np.array(caps_v)] if caps_v else []))
    T2 = np.vstack(tris + [np.array(extra, dtype=T.dtype)])
    return V2, T2


def remove_vertices_of(V, T, drop_vidx):
    """Delete the triangles that use any vertex in drop_vidx, then drop unused vertices."""
    drop = np.zeros(len(V), bool)
    drop[drop_vidx] = True
    T = T[~drop[T].any(1)]
    used = np.zeros(len(V), bool)
    used[T.ravel()] = True
    new_index = np.cumsum(used) - 1
    return V[used], new_index[T]