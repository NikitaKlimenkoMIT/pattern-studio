import math
import random

import numpy as np
import pytest

from cloth.mesher import _quality, mesh_piece
from examples import agent_loop, sew_skirt
from sketch import linework as lw

PANEL = sew_skirt.panel()


@pytest.fixture(scope="module")
def skirt():
    return sew_skirt.run()


def shaky(points, amp=0.15):
    rnd = random.Random(3)
    return [(x + rnd.uniform(-amp, amp), y + rnd.uniform(-amp, amp)) for x, y in points]


def test_mesh_fills_the_outline_without_slivers():
    v, f = map(np.array, mesh_piece(PANEL, 1.5))
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    area = np.abs((b - a)[:, 0] * (c - a)[:, 1] - (b - a)[:, 1] * (c - a)[:, 0]).sum() / 2
    assert area == pytest.approx((sew_skirt.WAIST + sew_skirt.HEM) / 2 * 45, rel=0.01)
    assert _quality(v, f).min() >= 0.02


def test_every_stitch_has_its_own_vertex():
    pts, _ = sew_skirt.outline(PANEL, 1.1)
    _, _, idx = mesh_piece(PANEL, 1.5, boundary_pts=pts)
    assert len(set(idx)) == len(pts)


def test_a_cutout_removes_cloth():
    hole = {**PANEL, "cutouts": [{"points": [[-4, 30], [4, 30], [4, 38], [-4, 38]], "smooth": False}]}
    v, f = mesh_piece(hole, 1.5)
    centres = np.array(v)[np.array(f)].mean(axis=1)
    assert not ((abs(centres[:, 0]) < 3.9) & (abs(centres[:, 1] - 34) < 3.9)).any()


def test_sewing_closes_the_seams(skirt):
    assert skirt["gap_before"] > 5
    assert skirt["gap_after"] < 0.5


def test_draped_cloth_keeps_its_length_and_stays_off_the_body(skirt):
    assert np.isfinite(skirt["draped"]).all()
    assert np.median(skirt["stretch"]) == pytest.approx(1.0, abs=0.03)
    assert skirt["stretch"].max() < 1.15
    assert skirt["sdf"].sample(skirt["draped"])[0].min() > -0.1


def test_the_waistband_stays_at_the_waist(skirt):
    assert skirt["draped"][:, 1].max() > sew_skirt.TOP - 4


def test_a_wobbly_straight_stroke_becomes_two_points():
    c = lw.clean(shaky([(i * 0.5, 20 + i * 0.1) for i in range(41)]))
    assert c["kind"] == "line" and len(c["points"]) == 2


def test_a_nearly_closed_stroke_becomes_a_loop():
    ring = [(6 * math.cos(t), 35 + 7 * math.sin(t)) for t in np.linspace(0, 6.0, 58)]
    assert lw.clean(shaky(ring))["kind"] == "loop"


def test_a_line_near_an_edge_lands_on_it():
    side = lw._edge_samples(PANEL)["side_left"]
    (x, y), _ = lw._nearest_on(side, (-25, 41))
    line = {"points": [[0, 40], [x + 0.6, y]], "kind": "line", "closed": False}
    s = lw.snap(line, PANEL)
    assert lw._nearest_on(side, s["points"][1])[1] < 0.01


def test_a_nearly_centred_line_is_made_symmetric():
    s = lw.snap({"points": [[-9, 40], [9.6, 40]], "kind": "line", "closed": False}, PANEL)
    assert s["points"][0][0] == pytest.approx(-s["points"][1][0])


def test_the_agent_corrects_itself_and_stops_on_pass():
    result, turns = agent_loop.run(verbose=False)
    assert result.startswith("PASS") and turns == 2
