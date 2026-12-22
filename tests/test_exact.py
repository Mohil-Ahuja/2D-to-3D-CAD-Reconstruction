import math

import pytest
from build123d import Axis, Box, Cone, Cylinder, Pos, Rot, fillet

from drawing2part.cad_kernel.metrics import volumetric_iou
from drawing2part.exact.drawing import VIEWS, draw
from drawing2part.exact.dxf import read_dxf, write_dxf
from drawing2part.exact.reconstruct import reconstruct

BLOCK = Box(40, 30, 20)
PARTS = {
    "block": BLOCK,
    "through hole": BLOCK - Pos(3, 2, 0) * Cylinder(3, 20),
    "blind hole": BLOCK - Pos(3, 2, 5) * Cylinder(3, 10),
    "step": BLOCK - Pos(10, 0, 5) * Box(20, 30, 10),
    "stepped shaft": Cylinder(10, 5) + Pos(0, 0, 7) * Cylinder(6, 9) - Cylinder(3, 40),
    "holes from two sides": BLOCK
    - Pos(-10, 0, 5) * Cylinder(4, 10)
    - Pos(8, 0, 0) * Rot(90, 0, 0) * Cylinder(3, 30),
    "crossing holes": Box(20, 20, 20) - Cylinder(3, 20) - Rot(90, 0, 0) * Cylinder(4, 20),
    "rounded top": fillet(BLOCK.edges().filter_by(Axis.X).group_by(Axis.Z)[-1], 4),
    "cuts from three sides": Box(30, 30, 30)
    - Pos(8, 8, 10) * Box(14, 14, 10)
    - Pos(-8, -12, 0) * Box(8, 6, 30)
    - Pos(0, 12, -12) * Box(30, 6, 6),
}


@pytest.mark.parametrize("name", PARTS)
def test_part_is_rebuilt_exactly(name):
    result = reconstruct(draw(PARTS[name]))
    assert result.complete
    assert len(result.answers) == 1
    assert result.answers[0].verified
    assert volumetric_iou(result.answers[0].part, PARTS[name]) == pytest.approx(1, abs=1e-6)


def test_unsupported_shape_is_not_verified():
    # Cones are not edge-on in any view, so the answer must not pass the check.
    assert not any(a.verified for a in reconstruct(draw(Cone(10, 5, 12))).answers)


def test_missing_line_is_reported():
    drawing = draw(PARTS["blind hole"])
    drawing.front = [c for c in drawing.front if c.kind == 2]
    result = reconstruct(drawing)
    assert result.conflicts
    assert not any(a.verified for a in result.answers)


def test_dxf_round_trip(tmp_path):
    part = PARTS["holes from two sides"]
    path = tmp_path / "part.dxf"
    before = draw(part)
    write_dxf(before, path)
    after = read_dxf(path)
    for view in VIEWS:
        assert len(after.curves(view)) == len(before.curves(view))
    answer = reconstruct(after).answers[0]
    assert answer.verified
    volume = sum(s.volume for s in answer.part.solids())
    assert volume == pytest.approx(40 * 30 * 20 - 10 * math.pi * 16 - 30 * math.pi * 9)


def test_script_builds_the_same_part():
    answer = reconstruct(draw(PARTS["through hole"])).answers[0]
    scope = {}
    exec(answer.script, scope)
    assert volumetric_iou(scope["part"], answer.part) == pytest.approx(1)
