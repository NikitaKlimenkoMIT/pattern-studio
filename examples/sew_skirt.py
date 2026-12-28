"""Mesh two flat panels, sew them into a skirt and drape it. No model needed.

    python -m examples.sew_skirt        writes out/skirt.png and out/skirt.obj

The body is a simple solid of revolution and the panels start on a cone
round it. The studio's own placement on a human body is not in this repo.
"""
import math
import time
from pathlib import Path

import numpy as np

from cloth import solver
from cloth.mesher import mesh_piece

OUT = Path(__file__).resolve().parents[1] / "out"

WAIST, HEM, TOP, BOTTOM = 35.0, 74.0, 60.0, 15.0     # cm
CELL = 1.5


def panel():
    """One trapezoid, drawn anticlockwise from the lower left corner."""
    a, b = (-HEM / 2, BOTTOM), (HEM / 2, BOTTOM)
    c, d = (WAIST / 2, TOP), (-WAIST / 2, TOP)
    names = ("hem", "side_right", "waist", "side_left")
    return {"id": "skirt", "edges": [
        {"name": n, "line_type": "line", "points": [p, q]}
        for n, p, q in zip(names, (a, b, c, d), (b, c, d, a))]}


def outline(piece, step):
    """Outline points, and which of them lie on each edge (ends included)."""
    pts, on = [], {}
    for e in piece["edges"]:
        (x0, y0), (x1, y1) = e["points"]
        k = max(1, round(math.hypot(x1 - x0, y1 - y0) / step))
        on[e["name"]] = list(range(len(pts), len(pts) + k + 1))
        pts += [(x0 + (x1 - x0) * i / k, y0 + (y1 - y0) * i / k) for i in range(k)]
    return pts, {n: [i % len(pts) for i in idx] for n, idx in on.items()}


def radius(y):
    """The body's radius at each height: hem, hip, waist, chest."""
    return np.interp(y, [0, 20, 42, 60, 80], [8.0, 12.0, 14.0, 10.5, 14.0])


def body_sdf(cell=1.0):
    lo = np.array([-45.0, -5.0, -45.0])
    n = (91, 91, 91)
    x, y, z = np.meshgrid(*[lo[k] + cell * np.arange(n[k]) for k in range(3)], indexing="ij")
    rho = np.maximum(np.hypot(x, z), 1e-6)
    slope = (radius(y + 0.5) - radius(y - 0.5))
    k = 1.0 / np.sqrt(1.0 + slope ** 2)
    grid = (rho - radius(y)) * k
    nrm = np.stack([x / rho * k, -slope * k, z / rho * k], axis=-1)
    return solver.SDF(grid, nrm, lo, cell)


def on_cone(flat, side, gap=0.88):
    """Roll a flat panel round the body, stopping short of closing."""
    x, y = flat[:, 0], flat[:, 1]
    width = np.interp(y, [BOTTOM, TOP], [HEM, WAIST])
    r = width / (math.pi * gap)
    return np.column_stack([r * np.sin(x / r), y, side * r * np.cos(x / r)])


def build():
    piece = panel()
    pts, on = outline(piece, CELL * 0.75)
    flat, faces, bidx = mesh_piece(piece, CELL, boundary_pts=pts)
    flat, n = np.array(flat), len(flat)
    placed = np.vstack([on_cone(flat, 1), on_cone(flat, -1)])
    flat3 = np.column_stack([np.vstack([flat, flat]), np.zeros(2 * n)])
    faces = faces + [[i + n for i in f] for f in faces]
    seams = np.array([(bidx[i], bidx[i] + n) for s in ("side_left", "side_right")
                      for i in on[s]], np.int32)
    return placed, flat3, faces, seams


def run():
    placed, flat, faces, seams = build()
    sdf = body_sdf()
    edges, rest = solver.unique_edges(faces, flat)
    t = time.time()
    sewn = solver.sew(placed, seams, edges, rest, np.zeros(len(placed), np.int32), sdf)

    # weld each stitch into one vertex, then drape
    to = np.arange(len(sewn))
    to[seams[:, 1]] = seams[:, 0]
    used, new = np.unique(to, return_inverse=True)
    faces = [[int(new[i]) for i in f] for f in faces]
    ab = np.sort(new[edges], axis=1)
    edges, first = np.unique(ab, axis=0, return_index=True)
    edges, rest = edges.astype(np.int32), rest[first]
    bend, brest = solver.bend_pairs(faces, sewn[used])
    draped = solver.drape(sewn[used], edges, rest, bend, brest, np.zeros(0, np.int64), sdf,
                          frames=30, cs=800, damp=0.98, radius=0.5, bend_stiff=0.1,
                          max_stretch=1.02)
    length = np.linalg.norm(draped[edges[:, 0]] - draped[edges[:, 1]], axis=1)
    return {"placed": placed, "seams": seams, "sewn": sewn, "draped": draped,
            "faces": faces, "stretch": length / rest, "sdf": sdf,
            "gap_before": float(np.linalg.norm(placed[seams[:, 0]] - placed[seams[:, 1]], axis=1).max()),
            "gap_after": float(np.linalg.norm(sewn[seams[:, 0]] - sewn[seams[:, 1]], axis=1).max()),
            "seconds": time.time() - t}


def picture(r, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    _, _, faces, _ = build()
    fig = plt.figure(figsize=(10, 5))
    y, a = np.meshgrid(np.linspace(0, 75, 40), np.linspace(0, 2 * np.pi, 60))
    shown = (("Placed", r["placed"], faces), ("Sewn and draped", r["draped"], r["faces"]))
    for i, (title, v, f) in enumerate(shown):
        ax = fig.add_subplot(1, 2, i + 1, projection="3d", computed_zorder=False)
        # matplotlib does not hide surfaces behind each other: draw the far
        # half of the cloth, then the body, then the near half
        f = np.array(f)
        mid = v[f].mean(axis=1)
        near = mid[:, 0] * math.cos(math.radians(25)) + mid[:, 2] * math.sin(math.radians(25)) > 0
        for part, z in ((f[~near], 1), (f[near], 3)):
            ax.plot_trisurf(v[:, 0], v[:, 2], v[:, 1], triangles=part, color="#4d8fd6",
                            linewidth=0, antialiased=False, zorder=z)
        ax.plot_surface(radius(y) * np.cos(a), radius(y) * np.sin(a), y, color="#c9c9cd",
                        linewidth=0, antialiased=False, zorder=2)
        ax.set_box_aspect((60, 60, 75), zoom=1.25)
        ax.set(xlim=(-30, 30), ylim=(-30, 30), zlim=(0, 75))
        ax.text2D(0.5, 0.0, title, transform=ax.transAxes, ha="center", fontsize=13)
        ax.view_init(12, 25)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=110)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    r = run()
    with open(OUT / "skirt.obj", "w") as f:
        f.writelines("v %.4f %.4f %.4f\n" % tuple(p) for p in r["draped"])
        f.writelines("f %d %d %d\n" % tuple(i + 1 for i in t) for t in r["faces"])
    picture(r, OUT / "skirt.png")
    print(f"{len(r['draped'])} vertices, sewn and draped in {r['seconds']:.1f}s")
    print(f"widest seam gap: {r['gap_before']:.1f}cm placed, {r['gap_after']:.2f}cm sewn")
    print(f"edge length against the flat pattern: median {np.median(r['stretch']):.3f}, "
          f"worst {r['stretch'].max():.3f}")
