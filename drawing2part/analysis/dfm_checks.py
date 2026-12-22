from typing import Any, Dict

from drawing2part.analysis.feature_enum import enumerate_features

MAX_DEPTH_TO_DIAMETER = 6.0
MIN_HOLE_DIAMETER = 2.0  # mm


def run_dfm_checks(part) -> Dict[str, Any]:
    """Flag holes that are hard to drill: too deep for their width, or very small."""
    warnings = []
    for feature in enumerate_features(part):
        if not feature.get("is_hole"):
            continue
        diameter = 2 * feature["radius"]
        ratio = feature["length"] / diameter
        if ratio > MAX_DEPTH_TO_DIAMETER:
            warnings.append({
                "type": "deep_hole",
                "feature_id": feature["id"],
                "message": f"The hole is {ratio:.1f} times deeper than it is wide.",
            })
        if diameter < MIN_HOLE_DIAMETER:
            warnings.append({
                "type": "small_hole",
                "feature_id": feature["id"],
                "message": f"The hole is only {diameter:.2f} mm wide.",
            })
    return {"summary": "warning" if warnings else "pass", "warnings": warnings, "errors": []}
