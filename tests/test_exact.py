import math

import ezdxf
import pytest
from build123d import (
    Axis,
    Box,
    Compound,
    Cone,
    Cylinder,
    Keep,
    Plane,
    Pos,
    Rot,
    Sphere,
    chamfer,
    fillet,
    split,
)

from drawing2part.cad_kernel.metrics import volumetric_iou
from drawing2part.exact.drawing import VIEWS, draw
from drawing2part.exact.dxf import read_dxf, write_dxf
from drawing2part.exact.reconstruct import reconstruct

BLOCK = Box(40, 30, 20)
SHAFT = Cylinder(10, 30)
ELBOW = Box(30, 30, 10) - Pos(8, 8, 0) * Box(14, 14, 10)
PLATE = fillet(Box(40, 30, 10).edges().filter_by(Axis.Z), 4)
POCKET = BLOCK - Pos(0, 0, 5) * fillet(Box(24, 16, 10).edges().filter_by(Axis.Z), 3)
RING = Cylinder(20, 6) - Cylinder(16, 6)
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
    "cone": Cone(10, 5, 12),
    "sideways cone": Rot(0, 90, 0) * Cone(10, 5, 12),
    "countersunk hole": BLOCK - Cylinder(3, 20) - Pos(0, 0, 8) * Cone(3, 7, 4),
    "drill tip": BLOCK - Pos(0, 0, 5) * Cylinder(4, 10) - Pos(0, 0, -1) * Cone(0, 4, 2),
    "ball end": Pos(0, 0, -10) * Cylinder(8, 20) + Sphere(8),
    "chamfered shaft": chamfer(SHAFT.edges(), 2),
    "filleted shaft": fillet(SHAFT.edges(), 2),
    "rounded everywhere": fillet(BLOCK.edges(), 3),
    # The chamfers meet in an inner corner, so no single cut makes them both.
    "chamfered elbow": chamfer(ELBOW.faces().sort_by(Axis.Z)[-1].edges(), 2),
    # Around each round corner the chamfer is a quarter of a cone.
    "chamfered plate": chamfer(PLATE.faces().sort_by(Axis.Z)[-1].edges(), 1),
    "chamfered pocket": chamfer(POCKET.faces().sort_by(Axis.Z)[-1].inner_wires()[0].edges(), 1),
    "cut corner": split(BLOCK, Plane(origin=(12, 7, 2), z_dir=(1, 1, 1)), keep=Keep.BOTTOM),
    "two cut corners": split(
        split(BLOCK, Plane(origin=(18, 13, 8), z_dir=(1, 2, 1.5)), keep=Keep.BOTTOM),
        Plane(origin=(-18, -10, 8), z_dir=(-1, -1, 1.5)),
        keep=Keep.BOTTOM,
    ),
    # The slot opens the ring, and the pins must not be taken for holes.
    "open ring": RING - Pos(18, 0, 0) * Box(10, 4, 6) + Pos(0, 18, 3) * Cylinder(1, 4),
}


@pytest.mark.parametrize("name", PARTS)
def test_part_is_rebuilt_exactly(name):
    result = reconstruct(draw(PARTS[name]))
    assert result.complete
    assert len(result.answers) == 1
    assert result.answers[0].verified
    assert volumetric_iou(result.answers[0].part, PARTS[name]) == pytest.approx(1, abs=1e-6)


def test_unsupported_shape_is_not_verified():
    # A hole that is askew to all views is not found, so no answer may pass the check.
    part = BLOCK - Rot(20, 35, 0) * Cylinder(3, 60)
    assert not any(a.verified for a in reconstruct(draw(part)).answers)


def test_fullest_answer_comes_first():
    # A small notch in a corner has the same drawing as the cut corners here.
    part = chamfer(BLOCK.edges(), 3)
    result = reconstruct(draw(part))
    assert all(a.verified for a in result.answers)
    assert len(result.answers) > 1
    assert volumetric_iou(result.answers[0].part, part) == pytest.approx(1, abs=1e-6)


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


def test_dxf_with_border_and_notes(tmp_path):
    path = tmp_path / "part.dxf"
    write_dxf(draw(PARTS["blind hole"]), path)
    doc = ezdxf.readfile(path)
    space = doc.modelspace()
    for grow in (30, 34):  # a double border
        space.add_lwpolyline(
            [(-20 - grow, -10 - grow), (90 + grow, -10 - grow), (90 + grow, 60 + grow),
             (-20 - grow, 60 + grow)], close=True,
        )
    space.add_lwpolyline([(60, -35), (115, -35), (115, -20), (60, -20)], close=True)
    space.add_line((60, -28), (115, -28))
    space.add_text("Plate", dxfattribs={"insert": (62, -26)})
    doc.layers.add("CENTER")
    space.add_line((3, -15), (3, 60), {"layer": "CENTER"})
    space.add_linear_dim(base=(0, -16), p1=(-20, -10), p2=(20, -10)).render()
    doc.saveas(path)
    answer = reconstruct(read_dxf(path)).answers[0]
    assert answer.verified
    volume = sum(s.volume for s in answer.part.solids())
    assert volume == pytest.approx(40 * 30 * 20 - 10 * math.pi * 9)


def test_dxf_with_views_out_of_line_is_refused(tmp_path):
    doc = ezdxf.new()
    for x, y in ((0, 0), (3, 40), (50, 0)):
        doc.modelspace().add_lwpolyline(
            [(x, y), (x + 20, y), (x + 20, y + 20), (x, y + 20)], close=True
        )
    path = tmp_path / "part.dxf"
    doc.saveas(path)
    with pytest.raises(ValueError, match="line up"):
        read_dxf(path)


def test_files_that_are_not_drawings_are_refused(tmp_path):
    path = tmp_path / "part.dxf"
    path.write_text("not a drawing")
    with pytest.raises(ValueError, match="not a DXF file"):
        read_dxf(path)
    with pytest.raises(ValueError, match="no solid"):
        draw(Compound(children=[]))


def test_script_builds_the_same_part():
    answer = reconstruct(draw(PARTS["through hole"])).answers[0]
    scope = {}
    exec(answer.script, scope)
    assert volumetric_iou(scope["part"], answer.part) == pytest.approx(1)
