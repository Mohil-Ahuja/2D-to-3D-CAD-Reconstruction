import os
from build123d import export_step


def export_part(part, path):
    """
    Exports a build123d part to a STEP file.
    """
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    export_step(part, path)
    return os.path.exists(path)


def validate_watertight(path):
    """
    Reads a STEP file and validates if it's watertight (a valid solid)
    using OpenCASCADE's BRepCheck_Analyzer via OCP (cadquery's OCCT wrapper).
    """
    if not os.path.exists(path):
        return False, "File not found"

    try:
        from OCP.STEPControl import STEPControl_Reader
        from OCP.BRepCheck import BRepCheck_Analyzer
        from OCP.IFSelect import IFSelect_RetDone

        reader = STEPControl_Reader()
        status = reader.ReadFile(path)

        if status != IFSelect_RetDone:
            return False, f"Failed to read STEP file, status: {status}"

        reader.TransferRoots()
        shape = reader.OneShape()

        if shape.IsNull():
            return False, "Shape is null"

        analyzer = BRepCheck_Analyzer(shape)
        is_valid = analyzer.IsValid()

        if not is_valid:
            return False, "Shape is not topologically valid (BRepCheck failed)"

        return True, "Valid watertight solid"

    except ImportError as e:
        return False, f"OCP is not available: {e}"
    except Exception as e:
        return False, f"Exception during validation: {str(e)}"


def shape_info(part):
    """
    Returns geometry summary: volume, surface area, face/edge/vertex counts.
    Useful for Phase 0 sanity checks — non-zero volume confirms a valid solid.
    """
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopAbs import TopAbs_FACE, TopAbs_EDGE, TopAbs_VERTEX
    from OCP.GProp import GProp_GProps
    from OCP.BRepGProp import BRepGProp

    shape = part.wrapped if hasattr(part, "wrapped") else part

    # Volume and surface area
    props = GProp_GProps()
    BRepGProp.VolumeProperties_s(shape, props)
    volume = props.Mass()

    sprops = GProp_GProps()
    BRepGProp.SurfaceProperties_s(shape, sprops)
    surface_area = sprops.Mass()

    # Count topological entities
    def count_entities(shape, entity_type):
        explorer = TopExp_Explorer(shape, entity_type)
        count = 0
        while explorer.More():
            count += 1
            explorer.Next()
        return count

    return {
        "volume": round(volume, 4),
        "surface_area": round(surface_area, 4),
        "num_faces": count_entities(shape, TopAbs_FACE),
        "num_edges": count_entities(shape, TopAbs_EDGE),
        "num_vertices": count_entities(shape, TopAbs_VERTEX),
    }
