"""Sew and drape in NumPy and C. No GPU and no Blender at runtime.

Units are centimetres, Y is up. The C part (solver.c) is compiled on first
import and reused after that.

    sew(...)    pulls the seams closed while the cloth keeps its size
    drape(...)  lets the sewn garment settle on the body under gravity
"""
import ctypes
import os
import subprocess
from pathlib import Path

import numpy as np


def _library():
    here = Path(__file__).resolve().parent
    src, lib = here / "solver.c", here / "_solver.so"
    if not lib.exists() or lib.stat().st_mtime < src.stat().st_mtime:
        cc = os.environ.get("CC", "cc")
        subprocess.run([cc, "-O3", "-shared", "-fPIC", str(src), "-o", str(lib), "-lm"],
                       check=True)
    return ctypes.CDLL(str(lib))


_LIB = _library()
_LIB.presolve_sweep.argtypes = [
    np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(np.int32, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(np.int32, flags="C_CONTIGUOUS"), ctypes.c_int,
    np.ctypeslib.ndpointer(np.int32, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(np.int32, flags="C_CONTIGUOUS"),
    ctypes.c_int, ctypes.c_int]
_LIB.drape_run.argtypes = [
    np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(np.int32, flags="C_CONTIGUOUS"), ctypes.c_int,
    np.ctypeslib.ndpointer(np.int32, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS"), ctypes.c_int,
    np.ctypeslib.ndpointer(np.int32, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS"), ctypes.c_int,
    np.ctypeslib.ndpointer(np.float32, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(np.float32, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS"),
    ctypes.c_double,
    np.ctypeslib.ndpointer(np.int32, flags="C_CONTIGUOUS"),
    ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
    ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_int,
    ctypes.c_double,
    np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS"),
    ctypes.c_int,
    np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")]


class SDF:
    """Trilinear signed distance + normal, both read from the baked grid.

    The normal is interpolated, not nearest-cell: a nearest-cell normal is
    discontinuous across cell boundaries, so neighbouring vertices get
    pushed in different directions and stick out as isolated spikes.
    """

    def __init__(self, grid, nrm, lo, cell):
        self.grid = grid.astype(np.float32)
        self.nrm = nrm.astype(np.float32)
        self._gflat = self.grid.ravel()
        self._nflat = self.nrm.reshape(-1, 3)
        self._sy = self.grid.shape[2]
        self._sx = self.grid.shape[1] * self.grid.shape[2]
        self.lo = np.asarray(lo, np.float64)
        self.cell = float(cell)
        self.dims = np.array(self.grid.shape)

    def sample(self, P):
        f = (P - self.lo) / self.cell
        i = np.floor(f).astype(np.int64)
        i = np.clip(i, 0, self.dims - 2)
        t = np.clip(f - i, 0.0, 1.0)
        d = np.zeros(len(P))
        n = np.zeros((len(P), 3))
        base = i[:, 0] * self._sx + i[:, 1] * self._sy + i[:, 2]
        t0, t1, t2 = t[:, 0], t[:, 1], t[:, 2]
        u0, u1, u2 = 1.0 - t0, 1.0 - t1, 1.0 - t2
        for a in (0, 1):
            wa = t0 if a else u0
            for b in (0, 1):
                wab = wa * (t1 if b else u1)
                for c in (0, 1):
                    w = wab * (t2 if c else u2)
                    idx = base + a * self._sx + b * self._sy + c
                    d += w * self._gflat.take(idx)
                    n += w[:, None] * self._nflat.take(idx, axis=0)
        ln = np.linalg.norm(n, axis=1, keepdims=True)
        return d, n / np.maximum(ln, 1e-12)


def unique_edges(faces, verts):
    seen = set()
    out = []
    for f in faces:
        f = [i for i in f if i >= 0]
        for a in range(len(f)):
            i, j = f[a], f[(a + 1) % len(f)]
            k = (min(i, j), max(i, j))
            if k not in seen:
                seen.add(k)
                out.append(k)
    e = np.array(out, np.int32).reshape(-1, 2)
    return e, np.linalg.norm(verts[e[:, 0]] - verts[e[:, 1]], axis=1)


def bend_pairs(faces, verts):
    from collections import defaultdict
    ef = defaultdict(list)
    for f in faces:
        f = [i for i in f if i >= 0]
        n = len(f)
        for a in range(n):
            i, j = f[a], f[(a + 1) % n]
            ef[(min(i, j), max(i, j))].append(f[(a + 2) % n])
    seen, out = set(), []
    for k, opps in ef.items():
        if len(opps) != 2:
            continue
        p, q = opps
        if p == q:
            continue
        bk = (min(p, q), max(p, q))
        if bk in seen or bk == k:
            continue
        seen.add(bk)
        out.append(bk)
    if not out:
        return np.zeros((0, 2), np.int32), np.zeros(0)
    b = np.array(out, np.int32).reshape(-1, 2)
    return b, np.linalg.norm(verts[b[:, 0]] - verts[b[:, 1]], axis=1)


def sew(placed, seams, edges, rest, piece_prio, sdf, iters=800, snaps=None,
             lead_frac=0.12, clearance=0.5):
    pos = np.array(placed, np.float64)
    sc = np.ascontiguousarray(seams, np.int32)
    ec = np.ascontiguousarray(edges, np.int32)
    rc = np.ascontiguousarray(rest, np.float64)
    e_pri = np.maximum(piece_prio[edges[:, 0]], piece_prio[edges[:, 1]])
    s_pri = (np.maximum(piece_prio[seams[:, 0]], piece_prio[seams[:, 1]])
             if len(seams) else np.zeros(0, np.int32))
    stages = sorted(set(piece_prio.tolist()))
    lead = max(1, int(iters * lead_frac))
    per = [lead] * (len(stages) - 1) + [iters - lead * (len(stages) - 1)]
    for si, st in enumerate(stages):
        e_on = np.ascontiguousarray((e_pri <= st).astype(np.int32))
        s_on = np.ascontiguousarray((s_pri <= st).astype(np.int32)) if len(seams) \
            else np.zeros(1, np.int32)
        v_on = piece_prio <= st
        done = 0
        while done < per[si]:
            chunk = min(10, per[si] - done)
            _LIB.presolve_sweep(pos, sc, s_on, len(seams), ec, rc, e_on,
                                len(edges), chunk)
            done += chunk
            d, n = sdf.sample(pos)
            hit = (d < clearance) & v_on
            if hit.any():
                pos[hit] += ((clearance - d[hit])[:, None] * n[hit])
            if snaps is not None:
                snaps.append(pos.copy())
    return pos


def drape(x, edges, rest, bend, brest, pins, sdf, frames=2, substeps=8,
          cs=1200, dt_fps=24.0, damp=0.0, radius=0.0, margin=0.0,
          friction=0.5, max_step=0.25, bend_stiff=0.4, max_vel=60.0,
          collide_iters=3, max_stretch=1.5, bend_scale=None, gs=1,
          snaps=None, vel=None):
    n = len(x)
    X = np.array(x, np.float64, copy=True)
    V = np.zeros((n, 3), np.float64) if vel is None else np.ascontiguousarray(vel, np.float64)
    fr = np.ones(n, np.int32)
    fr[pins] = 0
    E = np.ascontiguousarray(edges, np.int32)
    R = np.ascontiguousarray(rest, np.float64)
    B = np.ascontiguousarray(bend if len(bend) else np.zeros((1, 2)), np.int32)
    BR = np.ascontiguousarray(brest if len(brest) else np.zeros(1), np.float64)
    if bend_scale is None:
        BS = np.ones(max(1, len(bend)), np.float64)
    else:
        BS = np.ascontiguousarray(bend_scale, np.float64)
    dims = np.ascontiguousarray(np.array(sdf.grid.shape), np.int32)
    P = np.zeros((n, 3), np.float64)
    ACC = np.zeros((n, 3), np.float64)
    CNT = np.zeros(n, np.float64)
    _grid = np.ascontiguousarray(sdf.grid.ravel(), np.float32)
    _nrm = np.ascontiguousarray(sdf.nrm.reshape(-1, 3).ravel(), np.float32)
    _lo = np.ascontiguousarray(sdf.lo, np.float64)

    def _step(nframes):
        _LIB.drape_run(X, V, fr, n, E, R, len(edges), B, BR, len(bend),
                       _grid, _nrm, _lo, sdf.cell, dims,
                       nframes, substeps, max(1, cs // substeps),
                       dt_fps, damp, radius + margin, friction, max_step,
                       bend_stiff, max_vel, collide_iters, max_stretch, BS,
                       int(gs), P, ACC, CNT)

    if snaps is None:
        _step(frames)
    else:
        for _f in range(frames):
            _step(1)
            snaps.append(X.copy())
    return X
