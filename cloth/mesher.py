"""Triangulate a pattern piece to its exact flat outline, without slivers.

Clipping a regular grid against an irregular outline leaves needle triangles
along the boundary, and they show up as dark shards in the draped cloth.
This builds the mesh the other way round: sample the outline, add lattice
points only where they stand clear of it, run Delaunay on the union and keep
the triangles inside.
"""
import numpy as np
from scipy.spatial import Delaunay, cKDTree

from cloth.outline import piece_boundary, piece_bounds


def _resample_closed(poly, step):
    pts = []
    n = len(poly)
    for i in range(n):
        a = np.asarray(poly[i], float)
        b = np.asarray(poly[(i + 1) % n], float)
        seg = np.linalg.norm(b - a)
        k = max(1, int(round(seg / step)))
        for j in range(k):
            pts.append(a + (b - a) * (j / k))
    return np.array(pts)


def _inside(points, poly):
    """Vectorised even-odd point-in-polygon."""
    px, py = points[:, 0], points[:, 1]
    inside = np.zeros(len(points), bool)
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        cond = ((y1 > py) != (y2 > py))
        with np.errstate(divide="ignore", invalid="ignore"):
            xint = (x2 - x1) * (py - y1) / np.where(y2 - y1 == 0, np.nan, y2 - y1) + x1
        inside ^= cond & (px < xint)
    return inside


# Outline spacing as a share of the cell size, fine enough that no two
# stitches share a vertex.
BOUNDARY_FRAC = 0.5

# area / longest-edge^2: 0.433 for an equilateral triangle, 0 for a sliver.
MIN_TRI_QUALITY = 0.02


def _quality(pts, simplices):
    a, b, c = pts[simplices[:, 0]], pts[simplices[:, 1]], pts[simplices[:, 2]]
    ar = np.abs((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1])
                - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])) / 2.0
    L = np.maximum.reduce([np.linalg.norm(b - a, axis=1),
                           np.linalg.norm(c - b, axis=1),
                           np.linalg.norm(a - c, axis=1)])
    return ar / np.maximum(L ** 2, 1e-12)


def smooth_loop(points, per_span=8):
    """A closed smooth curve through a few points (Catmull-Rom), sampled."""
    P = [tuple(map(float, q)) for q in points]
    n = len(P)
    if n < 3:
        return P
    out = []
    for i in range(n):
        p0, p1, p2, p3 = P[i - 1], P[i], P[(i + 1) % n], P[(i + 2) % n]
        for k in range(per_span):
            s = k / per_span
            out.append(tuple(
                0.5 * ((2 * p1[a]) + (-p0[a] + p2[a]) * s
                       + (2 * p0[a] - 5 * p1[a] + 4 * p2[a] - p3[a]) * s * s
                       + (-p0[a] + 3 * p1[a] - 3 * p2[a] + p3[a]) * s ** 3)
                for a in (0, 1)))
    return out


def cutout_loops(piece):
    """Each cut-out of a piece as a closed polygon in the piece's own cm.
    Stored on the piece as "cutouts": [{"name", "points", "smooth"}]."""
    out = []
    for c in piece.get("cutouts") or []:
        pts = c.get("points") or []
        if len(pts) < 3:
            continue
        out.append(smooth_loop(pts) if c.get("smooth", True)
                   else [tuple(map(float, q)) for q in pts])
    return out


def mesh_piece(piece, cell_size=1.5, boundary_pts=None,
                        interior_pts=None):
    """Triangulate one piece.

    boundary_pts: explicit outline vertices. Pass the seam sample points and
    every boundary vertex is a stitch and every stitch a boundary vertex.
    interior_pts: points inside the outline that must exist as vertices, for
    example where a pocket is stitched on.

    Returns (verts_2d, faces), then the vertex index of each boundary point,
    then of each interior point, when those are given.
    """
    poly = np.array(piece_boundary(piece), float)
    xmin, xmax, ymin, ymax = piece_bounds(piece)

    dedup_map = None
    if boundary_pts is not None:
        boundary = np.asarray(boundary_pts, float)
        uniq, inv = [], np.empty(len(boundary), np.int64)
        for i, q in enumerate(boundary):
            hit = -1
            for j, u in enumerate(uniq):
                if abs(u[0] - q[0]) < 1e-7 and abs(u[1] - q[1]) < 1e-7:
                    hit = j
                    break
            if hit < 0:
                uniq.append(q); hit = len(uniq) - 1
            inv[i] = hit
        if len(uniq) != len(boundary):
            dedup_map = inv
            boundary = np.array(uniq)
    else:
        boundary = _resample_closed(poly, cell_size * BOUNDARY_FRAC)
    btree = cKDTree(boundary)

    xs = np.arange(xmin + cell_size * 0.5, xmax, cell_size)
    ys = np.arange(ymin + cell_size * 0.5, ymax, cell_size)
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    cand = np.column_stack([gx.ravel(), gy.ravel()])
    if len(cand):
        cand = cand[_inside(cand, poly)]
    if len(cand):
        cand = cand[btree.query(cand)[0] > 0.6 * cell_size]

    inner = np.zeros((0, 2))
    inner_map = None
    if interior_pts is not None and len(interior_pts):
        inner = np.asarray(interior_pts, float)
        _seen = {}
        _self = np.arange(len(inner))
        for _i, _q in enumerate(inner):
            _key = (round(float(_q[0]), 6), round(float(_q[1]), 6))
            if _key in _seen:
                _self[_i] = _seen[_key]
            else:
                _seen[_key] = _i
        _bd = btree.query(inner)[0]
        _hit = (_bd < 1e-6) | (_self != np.arange(len(inner)))
        if _hit.any():
            _bidx = btree.query(inner)[1]
            inner_map = np.full(len(inner), -1, np.int64)
            _dupe = {}
            for _i in range(len(inner)):
                if _bd[_i] < 1e-6:
                    inner_map[_i] = _bidx[_i]
                elif _self[_i] != _i:
                    _dupe[_i] = _self[_i]
            _keep = np.array([_i for _i in range(len(inner))
                              if inner_map[_i] < 0 and _i not in _dupe])
            _pos = {int(_v): _k for _k, _v in enumerate(_keep)}
            inner_dupe = _dupe
            inner_keep = _keep
            inner = inner[_keep] if len(_keep) else np.zeros((0, 2))
        if len(cand):
            cand = cand[cKDTree(inner).query(cand)[0] > 0.6 * cell_size]

    holes = []
    for _h in cutout_loops(piece):
        if len(_h) >= 3:
            holes.append(_resample_closed(np.asarray(_h, float),
                                          cell_size * BOUNDARY_FRAC))
    hole_pts = np.zeros((0, 2))
    if holes:
        hole_pts = np.vstack(holes)
        _have = np.vstack([b for b in (boundary, inner) if len(b)])
        hole_pts = hole_pts[cKDTree(_have).query(hole_pts)[0] > 1e-6]
        if len(cand):
            _in = np.zeros(len(cand), bool)
            for _h in holes:
                _in |= _inside(cand, _h)
            cand = cand[~_in]
        if len(cand) and len(hole_pts):
            cand = cand[cKDTree(hole_pts).query(cand)[0] > 0.6 * cell_size]

    pts = np.vstack([b for b in (boundary, inner, cand, hole_pts) if len(b)])
    tri = Delaunay(pts)
    cent = pts[tri.simplices].mean(axis=1)
    keep = _inside(cent, poly)
    for _h in holes:
        keep &= ~_inside(cent, _h)

    q = _quality(pts, tri.simplices)
    faces = tri.simplices[keep & (q >= MIN_TRI_QUALITY)]

    used = np.unique(faces)
    remap = -np.ones(len(pts), np.int64)
    remap[used] = np.arange(len(used))
    verts = pts[used]
    faces = remap[faces]
    out = ([tuple(v) for v in verts], [list(map(int, f)) for f in faces])
    if boundary_pts is not None:
        bidx = remap[np.arange(len(boundary))]
        if (bidx < 0).any():
            raise RuntimeError("boundary vertex missing from triangulation")
        if dedup_map is not None:
            bidx = bidx[dedup_map]
        if interior_pts is not None and len(interior_pts):
            kept = remap[len(boundary) + np.arange(len(inner))]
            if (kept < 0).any():
                raise RuntimeError("stitch-line vertex missing from triangulation")
            if inner_map is None:
                iidx = kept
            else:
                _pos = {int(_v): _k for _k, _v in enumerate(inner_keep)}
                iidx = np.empty(len(inner_map), np.int64)
                for _i, _b in enumerate(inner_map):
                    if _b >= 0:
                        iidx[_i] = remap[int(_b)]
                    elif _i in inner_dupe:
                        iidx[_i] = -1
                    else:
                        iidx[_i] = kept[_pos[_i]]
                for _i, _src in inner_dupe.items():
                    iidx[_i] = iidx[_src]
            return out[0], out[1], bidx.tolist(), np.asarray(iidx).tolist()
        return out[0], out[1], bidx.tolist()
    return out
