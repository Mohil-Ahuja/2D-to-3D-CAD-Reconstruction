import os

from build123d import export_step, import_step


def export_part(part, path):
    """Export a build123d part to a STEP file."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    export_step(part, path)
    return os.path.exists(path)


def validate_watertight(path):
    """Read a STEP file back and check that it holds a valid, closed solid."""
    if not os.path.exists(path):
        return False, "File not found"
    try:
        shape = import_step(path)
    except Exception as e:
        return False, f"Could not read the STEP file: {e}"
    solids = shape.solids()
    if not solids:
        return False, "No solid in the file"
    if not all(s.is_valid and s.volume > 0 for s in solids):
        return False, "The solid is not valid"
    return True, "Valid watertight solid"


def shape_info(part):
    """Volume, surface area, and face, edge and vertex counts."""
    return {
        "volume": round(part.volume, 4),
        "surface_area": round(part.area, 4),
        "num_faces": len(part.faces()),
        "num_edges": len(part.edges()),
        "num_vertices": len(part.vertices()),
    }
