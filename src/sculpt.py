"""
sculpt.py - mesh sculpting operations (numpy + Open3D).

Put this file in your project's src/ folder. It is used by sculpt_test.py now
and will be reused by the real hand-controlled prototype later.

The mesh vertices are edited IN PLACE through a numpy view, so nothing is
copied each frame.
"""
import numpy as np
import open3d as o3d
from scipy import sparse

# target vertex count -> sphere resolution (gives ~4.9k, ~50.9k and ~499k vertices)
SIZES = {5000: 50, 50000: 160, 500000: 500}


def make_sphere(target_vertices):
    """Create a unit sphere with roughly the requested number of vertices."""
    mesh = o3d.geometry.TriangleMesh.create_sphere(
        radius=1.0, resolution=SIZES[target_vertices]
    )
    mesh.compute_vertex_normals()
    mesh.paint_uniform_color([0.85, 0.70, 0.55])
    return mesh


def build_smoother(mesh):
    """
    Build a sparse neighbour table W once (slow for big meshes, then reused).
    (W @ V)[i] is the average position of the neighbours of vertex i.
    """
    n = len(mesh.vertices)
    T = np.asarray(mesh.triangles)
    a, b, c = T[:, 0], T[:, 1], T[:, 2]
    rows = np.concatenate([a, b, c, b, c, a])
    cols = np.concatenate([b, c, a, a, b, c])
    A = sparse.coo_matrix(
        (np.ones(len(rows)), (rows, cols)), shape=(n, n)
    ).tocsr()
    deg = np.asarray(A.sum(axis=1)).ravel()
    deg[deg == 0] = 1.0
    return sparse.diags(1.0 / deg).dot(A).tocsr()


def select(V, centre, radius):
    """
    Find vertices within `radius` of `centre`.
    Returns (indices, weights); weight is 1 at the centre and fades to 0 at the edge.
    """
    d2 = ((V - centre) ** 2).sum(axis=1)
    r2 = radius * radius
    idx = np.nonzero(d2 < r2)[0]
    w = (1.0 - d2[idx] / r2) ** 2
    return idx, w


def displace(V, N, idx, w, amount):
    """Move selected vertices along their normals. amount > 0 pulls out, < 0 pushes in."""
    V[idx] += N[idx] * (amount * w)[:, None]


def smooth(V, W, idx, w, lam):
    """Move selected vertices toward the average of their neighbours (lam in 0..1)."""
    target = W[idx].dot(V)
    V[idx] += (target - V[idx]) * (lam * w)[:, None]
