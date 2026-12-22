from build123d import Box, Cylinder

from drawing2part.analysis.costing import estimate_cost
from drawing2part.analysis.dfm_checks import run_dfm_checks
from drawing2part.analysis.feature_enum import enumerate_features


def holes(part):
    return [f for f in enumerate_features(part) if f.get("is_hole")]


def test_hole_and_shaft_are_told_apart():
    assert holes(Cylinder(5, 20)) == []
    (hole,) = holes(Box(20, 20, 10) - Cylinder(3, 10))
    assert (hole["radius"], hole["length"]) == (3, 10)


def test_deep_hole_is_flagged():
    shallow = Box(20, 20, 10) - Cylinder(2, 10)
    deep = Box(20, 20, 40) - Cylinder(2, 40)
    assert run_dfm_checks(shallow)["summary"] == "pass"
    assert [w["type"] for w in run_dfm_checks(deep)["warnings"]] == ["deep_hole"]


def test_cost_counts_only_holes():
    part = Box(20, 20, 10) - Cylinder(3, 10)
    assert estimate_cost(part)["feature_counts"] == {"holes": 1, "fillets": 0, "other": 0}
