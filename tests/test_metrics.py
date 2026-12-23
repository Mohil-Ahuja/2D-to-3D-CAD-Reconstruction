import pytest
from build123d import Box, Pos

from drawing2part.cad_kernel import metrics
from drawing2part.cad_kernel.metrics import compare, scale_free_iou, volumetric_iou


def test_identical_parts():
    assert volumetric_iou(Box(10, 20, 30), Box(10, 20, 30)) == pytest.approx(1)


def test_half_overlap():
    # The boxes share half of each: 1/2 / (1 + 1 - 1/2) = 1/3.
    assert volumetric_iou(Box(10, 10, 10), Pos(5, 0, 0) * Box(10, 10, 10)) == pytest.approx(1 / 3)


def test_separate_parts():
    assert volumetric_iou(Box(1, 1, 1), Pos(9, 0, 0) * Box(1, 1, 1)) == 0


def test_scale_free_iou_ignores_size_and_position():
    small, large = Box(1, 2, 3), Pos(7, 0, 0) * Box(10, 20, 30)
    assert volumetric_iou(small, large) < 0.1
    assert scale_free_iou(small, large) == pytest.approx(1)


def test_small_difference_is_seen():
    # An estimate from points can miss a dent of a thousandth of the volume.
    box = Box(10, 10, 10)
    assert compare(box, box - Pos(0, 0, 5) * Box(1, 1, 2)) == (pytest.approx(0.999), True)


def test_an_estimate_is_never_exact(monkeypatch):
    monkeypatch.setattr(metrics, "_common", lambda *_: None)
    value, exact = compare(Box(10, 10, 10), Box(10, 10, 10))
    assert value < 0.9999
    assert not exact
