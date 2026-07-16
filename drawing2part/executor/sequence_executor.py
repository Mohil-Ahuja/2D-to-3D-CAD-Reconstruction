import logging
from typing import List, Optional, Tuple

from build123d import (
    Align,
    Axis,
    BuildPart,
    BuildSketch,
    Circle,
    Location,
    Locations,
    Mode,
    Plane,
    Rectangle,
    chamfer,
    extrude,
    fillet,
)

logger = logging.getLogger(__name__)


def _make_plane(plane_str: str, origin) -> Plane:
    ox, oy, oz = (origin[0], origin[1], origin[2]) if origin else (0.0, 0.0, 0.0)
    loc = Location((ox, oy, oz))
    if plane_str == "XY":
        return loc * Plane.XY
    elif plane_str == "XZ":
        return loc * Plane.XZ
    else:  # YZ
        return loc * Plane.YZ


def execute_op_sequence(ops: List[dict]) -> Tuple[Optional[object], List[str]]:
    execution_log: List[str] = []

    builder = BuildPart()
    builder.__enter__()
    sketch_builder = None

    def _close_sketch():
        nonlocal sketch_builder
        if sketch_builder is not None:
            sketch_builder.__exit__(None, None, None)
            sketch_builder = None

    for idx, op in enumerate(ops):
        op_type = op.get("type")
        try:
            if op_type == "new_sketch":
                _close_sketch()
                plane_str = op.get("plane", "XY")
                origin = op.get("origin")
                sketch_plane = _make_plane(plane_str, origin)
                sketch_builder = BuildSketch(sketch_plane)
                sketch_builder.__enter__()
                execution_log.append(f"Success [{idx}]: {op_type}")

            elif op_type == "end_sketch":
                _close_sketch()
                execution_log.append(f"Success [{idx}]: {op_type}")

            elif op_type == "rect":
                if sketch_builder is None:
                    raise ValueError("No active sketch context")
                cx = op.get("cx", 0)
                cy = op.get("cy", 0)
                with Locations((cx, cy)):
                    Rectangle(op["w"], op["h"])
                execution_log.append(f"Success [{idx}]: {op_type}")

            elif op_type == "circle":
                if sketch_builder is None:
                    raise ValueError("No active sketch context")
                cx = op.get("cx", 0)
                cy = op.get("cy", 0)
                with Locations((cx, cy)):
                    Circle(op["r"])
                execution_log.append(f"Success [{idx}]: {op_type}")

            elif op_type == "extrude":
                _close_sketch()
                dist = op["distance"]
                direction = op.get("direction", "up")
                if direction == "down":
                    dist = -dist
                extrude(amount=dist, mode=Mode.ADD)
                execution_log.append(f"Success [{idx}]: {op_type}")

            elif op_type == "cut":
                _close_sketch()
                dist = op["distance"]
                direction = op.get("direction", "down")
                if direction == "down":
                    dist = -dist
                extrude(amount=dist, mode=Mode.SUBTRACT)
                execution_log.append(f"Success [{idx}]: {op_type}")

            elif op_type == "fillet":
                _close_sketch()
                r = op["radius"]
                sel = op.get("edge_selector", "Z_axes")
                if sel == "Z_axes":
                    edges = builder.edges().filter_by(Axis.Z)
                elif sel == "X_axes":
                    edges = builder.edges().filter_by(Axis.X)
                elif sel == "Y_axes":
                    edges = builder.edges().filter_by(Axis.Y)
                else:
                    edges = builder.edges()
                if edges:
                    fillet(edges, radius=r)
                    execution_log.append(f"Success [{idx}]: {op_type}")
                else:
                    execution_log.append(f"Warning [{idx}]: fillet - no edges for selector {sel}")

            elif op_type == "chamfer":
                _close_sketch()
                d = op["distance"]
                sel = op.get("edge_selector", "Z_axes")
                if sel == "Z_axes":
                    edges = builder.edges().filter_by(Axis.Z)
                else:
                    edges = builder.edges()
                if edges:
                    chamfer(edges, length=d)
                    execution_log.append(f"Success [{idx}]: {op_type}")
                else:
                    execution_log.append(f"Warning [{idx}]: chamfer - no edges for selector {sel}")

            else:
                execution_log.append(f"Warning [{idx}]: Unsupported op_type '{op_type}'")

        except Exception as e:
            execution_log.append(f"Error [{idx}] {op_type}: {str(e)}")
            continue

    _close_sketch()
    builder.__exit__(None, None, None)

    if hasattr(builder, "part") and builder.part is not None:
        return builder.part, execution_log
    else:
        execution_log.append("Error: Final part is empty or invalid")
        return None, execution_log
