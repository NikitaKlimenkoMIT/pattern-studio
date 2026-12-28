"""Sketched strokes -> guide lines an edit can act on.

A quick sketch shows INTENT, not geometry. Used raw, a stroke wobbles,
doubles back and stops a few millimetres short of the seam it was aimed
at. This module turns stroke points - already in a piece's own flat
centimetres - into what a patternmaker would have drawn with a ruler and a
curve: smoothed to a few control points, straight when it was meant
straight, closed when it was meant closed, and tied to the edges, corners
and marks it was drawn towards. Every line is then described in words and
is always called approximate, because it is.

No model is involved here: these are pure functions over points and the
pattern.

    guides, notes = linework.build(rays, design)

`rays` is what the page records: [piece_id, x, y] per stroke point, with a
null between strokes. `guides` is {piece_id: [[[x, y], ...], ...]} - the
shape the edit tools already take. `notes` is one sentence per line.
"""
from __future__ import annotations

import math

from cloth.outline import edge_points

# How close counts. Small on purpose: a deliberate off-centre or slanted
# line must survive.
SNAP_CM = 1.5            # an end this near an edge, corner or mark is ON it
SNAP_DEG = 10.0          # a line this near level / upright / parallel IS so
STRAIGHT_FRAC = 0.03     # worst wobble, as a share of the line's length
CLOSE_FRAC = 0.10        # gap between the ends, as a share of its length
MIN_LINE_CM = 2.0        # shorter than this is a slip of the hand
JUMP_CM = 10.0           # consecutive points this far apart are not one line
LOOP_POINTS = 8


MAX_CONTROL_POINTS = 8


def _to_control_points(pts, want=None):
    """Reduce a sampled curve to the control points that reproduce it.

    Tries 3 control points first and adds one at a time until the curve
    through them follows the samples closely, so a shape that really is a
    simple arc is stored as a simple arc.
    """
    pts = [(float(x), float(y)) for x, y in pts]
    if len(pts) <= 3:
        return pts
    total = sum(math.dist(pts[i], pts[i + 1]) for i in range(len(pts) - 1))
    cum, run = [0.0], 0.0
    for i in range(len(pts) - 1):
        run += math.dist(pts[i], pts[i + 1])
        cum.append(run)

    def at(s):
        for i in range(1, len(cum)):
            if cum[i] >= s:
                span = cum[i] - cum[i - 1]
                f = 0.0 if span < 1e-12 else (s - cum[i - 1]) / span
                return (pts[i - 1][0] + (pts[i][0] - pts[i - 1][0]) * f,
                        pts[i - 1][1] + (pts[i][1] - pts[i - 1][1]) * f)
        return pts[-1]

    lo = 3 if want is None else int(want)
    hi = MAX_CONTROL_POINTS if want is None else int(want)
    best = None
    for n in range(max(3, lo), max(3, hi) + 1):
        cand = [at(total * k / (n - 1)) for k in range(n)]
        # how far the curve through these controls strays from the samples
        drawn = edge_points({"line_type": "curve", "points": cand})
        err = max(min(math.dist(q, d) for d in drawn) for q in pts)
        best = cand
        if err <= 0.25:                 # 2.5mm - below the mesh cell size
            break
    return best


def _length(pts):
    return sum(math.dist(pts[i], pts[i + 1]) for i in range(len(pts) - 1))


def _resample(pts, step=0.5):
    """Even spacing along the stroke, so a slow part of the hand does not
    count for more than a fast one."""
    total = _length(pts)
    if total < 1e-9:
        return [tuple(pts[0])]
    n = max(2, int(round(total / step)) + 1)
    out, i, run = [], 0, 0.0
    for k in range(n):
        s = total * k / (n - 1)
        while i < len(pts) - 2 and run + math.dist(pts[i], pts[i + 1]) < s:
            run += math.dist(pts[i], pts[i + 1])
            i += 1
        seg = math.dist(pts[i], pts[i + 1]) or 1e-12
        f = min(max((s - run) / seg, 0.0), 1.0)
        out.append((pts[i][0] + (pts[i + 1][0] - pts[i][0]) * f,
                    pts[i][1] + (pts[i + 1][1] - pts[i][1]) * f))
    return out


def _smooth(pts, passes=3, closed=False):
    """Take the hand tremor out; the ends of an open line stay put."""
    p = [tuple(q) for q in pts]
    n = len(p)
    for _ in range(passes):
        q = list(p)
        rng = range(n) if closed else range(1, n - 1)
        for i in rng:
            a, b, c = p[(i - 1) % n], p[i], p[(i + 1) % n]
            q[i] = ((a[0] + 2 * b[0] + c[0]) / 4, (a[1] + 2 * b[1] + c[1]) / 4)
        p = q
    return p


def clean(points):
    """One stroke -> {"points", "kind": line|curve|loop, "closed"}.

    A loop comes back as LOOP_POINTS points round its outline (first point
    not repeated); a line as its two ends; a curve as at most eight control
    points, the same form the pattern's own edges are stored in.
    """
    pts = [(float(x), float(y)) for x, y in points]
    pts = [q for i, q in enumerate(pts) if i == 0 or math.dist(q, pts[i - 1]) > 1e-6]
    if len(pts) < 2:
        return None
    total = _length(pts)
    if total < MIN_LINE_CM:
        return None
    if math.dist(pts[0], pts[-1]) < CLOSE_FRAC * total and total > 3 * MIN_LINE_CM:
        ring = _smooth(_resample(pts + [pts[0]])[:-1], closed=True)
        n = len(ring)
        loop = [ring[int(round(k * n / LOOP_POINTS)) % n] for k in range(LOOP_POINTS)]
        return {"points": [list(q) for q in loop], "kind": "loop", "closed": True}
    a, b = pts[0], pts[-1]
    chord = math.dist(a, b) or 1e-12
    ux, uy = (b[0] - a[0]) / chord, (b[1] - a[1]) / chord
    dev = max(abs(-(q[0] - a[0]) * uy + (q[1] - a[1]) * ux) for q in pts)
    if dev < STRAIGHT_FRAC * total:
        return {"points": [list(a), list(b)], "kind": "line", "closed": False}
    cp = _to_control_points(_smooth(_resample(pts)))
    return {"points": [[float(x), float(y)] for x, y in cp], "kind": "curve",
            "closed": False}


# ---- snapping -------------------------------------------------------------

def _edge_samples(piece):
    return {e["name"]: [tuple(q) for q in edge_points(e)] for e in piece["edges"]}


def _centre_line(piece, tol=0.2):
    """x of the line the outline mirrors itself about, or None."""
    pts = [q for poly in _edge_samples(piece).values() for q in poly]
    c = min(x for x, _ in pts) + max(x for x, _ in pts)
    ok = all(min(math.dist((c - x, y), q) for q in pts) < tol for x, y in pts)
    return c if ok else None


def _nearest_on(poly, p):
    """Closest point on a polyline, and how far."""
    best, bd = None, float("inf")
    for i in range(len(poly) - 1):
        a, b = poly[i], poly[i + 1]
        dx, dy = b[0] - a[0], b[1] - a[1]
        ll = dx * dx + dy * dy
        t = 0.0 if ll < 1e-12 else max(0.0, min(1.0, ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / ll))
        q = (a[0] + dx * t, a[1] + dy * t)
        d = math.dist(q, p)
        if d < bd:
            best, bd = q, d
    return best, bd


def _snap_point(p, piece, samples):
    """Corner or mark first - they are authored points - then the nearest
    place on an edge. Returns (point, what it snapped to or None)."""
    cands = []
    for e in piece["edges"]:
        for end, word in ((e["points"][0], "start"), (e["points"][-1], "end")):
            cands.append((math.dist(end, p), tuple(end), f"the corner at the {word} of {e['name']}"))
    for mark in piece.get("marks") or []:
        if mark.get("point"):
            cands.append((math.dist(mark["point"], p), tuple(mark["point"]), f"mark {mark['name']}"))
    d, q, what = min(cands, default=(float("inf"), None, None))
    if d <= SNAP_CM:
        return q, what
    best = (float("inf"), None, None)
    for name, poly in samples.items():
        q, d = _nearest_on(poly, p)
        if d < best[0]:
            best = (d, q, f"edge {name}")
    return (best[1], best[2]) if best[0] <= SNAP_CM else (tuple(p), None)


def _angle(a, b):
    return math.degrees(math.atan2(b[1] - a[1], b[0] - a[0]))


def _fold(deg):
    """Difference between two directions, ignoring which way the line runs."""
    return abs((deg + 90.0) % 180.0 - 90.0)


def snap(line, piece):
    """Tie a cleaned line to the piece it was drawn on. Returns a new line
    with `snapped` listing what moved, in words."""
    if line is None:
        return None
    pts = [tuple(q) for q in line["points"]]
    out = dict(line)
    notes = []
    samples = _edge_samples(piece)

    if not line["closed"]:
        moved = [False, False]
        for i, k in ((0, 0), (1, -1)):
            q, what = _snap_point(pts[k], piece, samples)
            if what and math.dist(q, pts[k]) > 1e-9:
                pts[k] = q
                moved[i] = True
                notes.append(f"its {'start' if i == 0 else 'end'} was moved onto {what}")
            elif what:
                moved[i] = True
        # direction, for a straight line neither of whose ends is tied down
        if line["kind"] == "line" and not any(moved):
            ang = _angle(pts[0], pts[1])
            targets = [(0.0, "level"), (90.0, "upright")]
            for name, poly in samples.items():
                targets.append((_angle(poly[0], poly[-1]), f"parallel to {name}"))
            off, tgt, word = min(((_fold(ang - t), t, w) for t, w in targets), key=lambda z: z[0])
            if 1e-6 < off <= SNAP_DEG:
                mx, my = (pts[0][0] + pts[1][0]) / 2, (pts[0][1] + pts[1][1]) / 2
                half = math.dist(pts[0], pts[1]) / 2
                # keep the way the line was drawn
                best = min((tgt, tgt + 180.0), key=lambda t: abs((ang - t + 180) % 360 - 180))
                dx, dy = math.cos(math.radians(best)) * half, math.sin(math.radians(best)) * half
                pts = [(mx - dx, my - dy), (mx + dx, my + dy)]
                notes.append(f"it was made {word}")

    # on a piece that mirrors itself, a nearly symmetric line is made symmetric
    c = _centre_line(piece)
    if c is not None:
        refl = [(c - x, y) for x, y in reversed(pts)] if not line["closed"] \
            else [(c - x, y) for x, y in pts]
        if line["closed"]:
            # match each point to the nearest reflected one
            pairs = [(p, min(refl, key=lambda r: math.dist(r, p))) for p in pts]
        else:
            pairs = list(zip(pts, refl))
        worst = max(math.dist(p, r) for p, r in pairs)
        if 1e-6 < worst <= SNAP_CM:
            pts = [((p[0] + r[0]) / 2, (p[1] + r[1]) / 2) for p, r in pairs]
            notes.append("it was made symmetric about the piece's centre")

    out["points"] = [[round(x, 3), round(y, 3)] for x, y in pts]
    out["snapped"] = notes
    return out


# ---- describing -----------------------------------------------------------

def describe(line, piece):
    """One sentence a patternmaker would recognise. Always says approximate."""
    pts = [tuple(q) for q in line["points"]]
    xs, ys = [q[0] for q in pts], [q[1] for q in pts]
    cx, cy = sum(xs) / len(xs), sum(ys) / len(ys)
    samples = _edge_samples(piece)

    def near_edge(p):
        return min(((_nearest_on(poly, p)[1], name) for name, poly in samples.items()),
                   default=(float("inf"), None))

    def near_mark(p):
        marks = [q for q in piece.get("marks") or [] if q.get("point")]
        if not marks:
            return None
        q = min(marks, key=lambda z: math.dist(z["point"], p))
        dx, dy = p[0] - q["point"][0], p[1] - q["point"][1]
        if math.hypot(dx, dy) < 0.5:
            return f"at mark {q['name']}"
        parts = []
        if abs(dy) >= 0.5:
            parts.append(f"{abs(dy):.0f}cm {'above' if dy > 0 else 'below'}")
        if abs(dx) >= 0.5:
            parts.append(f"{abs(dx):.0f}cm to the {'+x' if dx > 0 else '-x'} side of")
        return f"{' and '.join(parts)} mark {q['name']}"

    pid = piece["id"]
    if line["closed"]:
        w, h = max(xs) - min(xs), max(ys) - min(ys)
        d, name = near_edge((cx, cy))
        where = near_mark((cx, cy)) or f"{d:.0f}cm from edge {name}"
        text = (f"On {pid}: a closed loop about {w:.0f}cm wide and {h:.0f}cm tall, "
                f"centred {where}")
    else:
        length = _length([tuple(q) for q in edge_points(
            {"line_type": "curve" if len(pts) > 2 else "line", "points": pts})])
        kind = "a straight line" if line["kind"] == "line" else "a curve"
        ends = []
        for p in (pts[0], pts[-1]):
            d, name = near_edge(p)
            ends.append(f"a point on edge {name}" if d < 0.05
                        else (near_mark(p) or f"{d:.0f}cm from edge {name}"))
        # does it run alongside one edge?
        gaps = {name: [_nearest_on(poly, p)[1] for p in pts] for name, poly in samples.items()}
        name, g = min(gaps.items(), key=lambda kv: max(kv[1]) - min(kv[1]))
        beside = ""
        if max(g) - min(g) < 1.5 and max(g) < 15 and min(g) > 0.2:
            beside = f", running alongside edge {name} about {sum(g) / len(g):.0f}cm inside it"
        text = (f"On {pid}: {kind} about {length:.0f}cm long, from {ends[0]} to {ends[1]}"
                f"{beside}")
    if line.get("snapped"):
        text += " (" + "; ".join(line["snapped"]) + ")"
    # an operation that places something needs numbers, not only words
    show = pts if len(pts) <= 8 else [pts[round(k * (len(pts) - 1) / 7)] for k in range(8)]
    text += (". Its points, in cm on " + pid + ": "
             + ", ".join(f"({x:.1f}, {y:.1f})" for x, y in show))
    return text + ". This line is approximate: adjust it as needed to make a sound piece."


# ---- from the page's stroke points to guides -------------------------------

def split_by_piece(rays):
    """[piece, x, y] points with nulls between strokes -> [(piece, [points])].

    A stroke is cut where it changes piece, and where two consecutive points
    are JUMP_CM apart on the flat piece - that is a point which sat on a seam
    and mapped to the other side of it, not a line the user drew. Fragments
    too short to mean anything are dropped.
    """
    out, cur = [], None
    for r in rays or []:
        if not r:
            cur = None
            continue
        try:
            pid, p = str(r[0]), (float(r[1]), float(r[2]))
        except (TypeError, ValueError, IndexError):
            continue
        if cur is None or cur[0] != pid or math.dist(cur[1][-1], p) > JUMP_CM:
            cur = (pid, [])
            out.append(cur)
        cur[1].append(p)
    return [(pid, pts) for pid, pts in out
            if len(pts) >= 2 and _length(pts) >= MIN_LINE_CM]


def build(rays, design):
    """Everything above, in order. Returns (guides, notes, lines) where
    `lines` keeps each cleaned line with its piece for the page to draw."""
    by_id = {p["id"]: p for p in design.get("pieces", [])}
    guides, notes, lines = {}, [], []
    for pid, pts in split_by_piece(rays):
        piece = by_id.get(pid)
        if piece is None:
            continue
        line = snap(clean(pts), piece)
        if line is None:
            continue
        guides.setdefault(pid, []).append(line["points"])
        notes.append(describe(line, piece))
        lines.append({"piece": pid, **line})
    return guides, notes, lines
