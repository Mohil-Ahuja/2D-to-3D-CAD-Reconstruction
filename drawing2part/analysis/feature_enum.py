from typing import Any, Dict, List

from build123d import GeomType, Vector

_NAMES = {
    GeomType.PLANE: "planar",
    GeomType.CYLINDER: "cylindrical",
    GeomType.CONE: "conical",
    GeomType.SPHERE: "spherical",
    GeomType.TORUS: "toroidal_fillet",
}


def _is_hole(face) -> bool:
    """True if a cylindrical face points at its own axis, so material is outside it."""
    point = face.position_at(0.5, 0.5)
    axis = face.axis_of_rotation
    offset = point - axis.position
    radial = offset - axis.direction * offset.dot(axis.direction)
    return face.normal_at(point).dot(Vector(radial)) < 0


def enumerate_features(part) -> List[Dict[str, Any]]:
    """List the faces of a part with their type, radius and, for cylinders, length."""
    features = []
    for i, face in enumerate(part.faces()):
        kind = _NAMES.get(face.geom_type, "unknown")
        feature = {"id": f"F{i}", "type": kind, "radius": None}
        if kind == "cylindrical":
            axis = face.axis_of_rotation.direction
            along = [v.center().dot(axis) for v in face.vertices()]
            feature["radius"] = round(face.radius, 2)
            feature["length"] = round(max(along) - min(along), 2)
            feature["is_hole"] = _is_hole(face)
        elif kind == "spherical":
            feature["radius"] = round(face.radius, 2)
        features.append(feature)
    return features
