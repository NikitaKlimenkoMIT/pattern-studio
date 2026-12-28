"""A piece's outline: a closed chain of named edges, straight or curved."""
import math

CURVE_SAMPLES = 14  # points per curve edge - lower than viz.py's 60, keeps triangulation fast


def _catmull_rom(points, samples, alpha=0.5):
    """Centripetal Catmull-Rom through every authored point.

    Replaces a degree-(n-1) polynomial fit, which OSCILLATES - the same Runge
    effect that corrugated the fitted surfaces, here in the 2D outline. A
    quartic through a 5-point neckline overshot its own endpoint by 0.46cm and
    doubled back; the mirrored neckline on the other side did too, so the two
    crossed at centre front. That tiny loop makes the piece outline
    self-intersecting, which silently reduced a 48x57cm panel to 22 vertices
    when the mesher tried to Boolean-clip a grid to it.

    Centripetal parameterisation (alpha=0.5) is the standard guarantee of no
    cusps and no self-intersection within a segment.
    """
    pts = [tuple(p) for p in points]
    # phantom ends so the curve starts and ends exactly on the authored points
    P = ([(2 * pts[0][0] - pts[1][0], 2 * pts[0][1] - pts[1][1])] + pts
         + [(2 * pts[-1][0] - pts[-2][0], 2 * pts[-1][1] - pts[-2][1])])
    nseg = len(pts) - 1
    per = max(2, samples // nseg)
    out = []
    for i in range(nseg):
        p0, p1, p2, p3 = P[i], P[i + 1], P[i + 2], P[i + 3]
        t0 = 0.0
        t1 = t0 + math.dist(p0, p1) ** alpha
        t2 = t1 + math.dist(p1, p2) ** alpha
        t3 = t2 + math.dist(p2, p3) ** alpha
        last = (i == nseg - 1)
        count = per + 1 if last else per
        for s in range(count):
            u = s / (count - 1) if last else s / per
            if t1 == t0 or t2 == t1 or t3 == t2:
                out.append(_lerp(p1, p2, u))
                continue
            t = t1 + (t2 - t1) * u
            a1 = _lerp(p0, p1, (t - t0) / (t1 - t0))
            a2 = _lerp(p1, p2, (t - t1) / (t2 - t1))
            a3 = _lerp(p2, p3, (t - t2) / (t3 - t2))
            b1 = _lerp(a1, a2, (t - t0) / (t2 - t0))
            b2 = _lerp(a2, a3, (t - t1) / (t3 - t1))
            out.append(_lerp(b1, b2, (t - t1) / (t2 - t1)))
    return out


def edge_points(edge):
    points = [tuple(p) for p in edge["points"]]
    if edge["line_type"] == "curve" and 3 <= len(points) <= 8:
        return _catmull_rom(points, CURVE_SAMPLES)
    return points


def piece_boundary(piece):
    pts = []
    for edge in piece["edges"]:
        pts.extend(edge_points(edge))
    cleaned = [pts[0]]
    for p in pts[1:]:
        if math.hypot(p[0] - cleaned[-1][0], p[1] - cleaned[-1][1]) > 1e-4:
            cleaned.append(p)
    if math.hypot(cleaned[0][0] - cleaned[-1][0], cleaned[0][1] - cleaned[-1][1]) < 1e-4:
        cleaned.pop()
    return cleaned


def piece_bounds(piece):
    xs = [x for e in piece["edges"] for x, _ in e["points"]]
    ys = [y for e in piece["edges"] for _, y in e["points"]]
    return min(xs), max(xs), min(ys), max(ys)
