"""Reads and writes three-view drawings as DXF, in third-angle layout.

The top view sits above the front view and the right view sits to its right.
Hidden edges are on a layer or linetype whose name has "hidden" or "dash" in it.
Text, dimensions, centre lines, a border and a title block are left out.
"""

import itertools
import math

from drawing2part.exact.drawing import HIDDEN, VIEWS, VISIBLE, Arc, Drawing, Freeform, Line

# Lines on layers or linetypes with these names are not edges of the part.
NOT_EDGES = (
    "center", "centre", "phantom", "dim", "border", "frame", "title", "text", "note",
    "defpoints", "viewport", "construction",
)


def _move(curve, dx, dy):
    def shift(p):
        return p[0] + dx, p[1] + dy

    if isinstance(curve, Line):
        return Line(shift(curve.p), shift(curve.q), curve.kind)
    if isinstance(curve, Arc):
        return Arc(shift(curve.center), curve.radius, curve.start, curve.sweep, curve.kind)
    return Freeform(tuple(map(shift, curve.points)), curve.kind)


def _bounds(curve):
    if isinstance(curve, Line):
        points = [curve.p, curve.q]
    elif isinstance(curve, Arc):
        points = [*curve.ends]
        points += [
            curve.point(n * math.pi / 2)
            for n in range(4)
            if curve.contains_angle(n * math.pi / 2)
        ]
    else:
        points = curve.points
    x, y = zip(*points)
    return min(x), min(y), max(x), max(y)


def _join(boxes):
    a, b, c, d = zip(*boxes)
    return min(a), min(b), max(c), max(d)


def write_dxf(drawing, path):
    import ezdxf

    doc = ezdxf.new(setup=True)
    doc.layers.add("VISIBLE")
    doc.layers.add("HIDDEN", linetype="HIDDEN")
    space = doc.modelspace()
    boxes = {v.name: _join(map(_bounds, drawing.everything(v))) for v in VIEWS}
    front, top, right = boxes["front"], boxes["top"], boxes["right"]
    gap = 0.3 * max(front[2] - front[0], front[3] - front[1], top[3] - top[1])
    offsets = {
        "front": (0, 0),
        "top": (0, front[3] + gap - top[1]),
        "right": (front[2] + gap - right[0], 0),
    }
    for view in VIEWS:
        for curve in drawing.everything(view):
            curve = _move(curve, *offsets[view.name])
            style = {"layer": "VISIBLE" if curve.kind == VISIBLE else "HIDDEN"}
            if isinstance(curve, Line):
                space.add_line(curve.p, curve.q, style)
            elif isinstance(curve, Freeform):
                space.add_lwpolyline(curve.points, dxfattribs=style)
            elif curve.sweep > 2 * math.pi - 1e-9:
                space.add_circle(curve.center, curve.radius, style)
            else:
                a, b = math.degrees(curve.start), math.degrees(curve.start + curve.sweep)
                space.add_arc(curve.center, curve.radius, a, b, dxfattribs=style)
    doc.saveas(path)


def _curves(entity, kind):
    name = entity.dxftype()
    if name == "LINE":
        p, q = entity.dxf.start, entity.dxf.end
        return [Line((p.x, p.y), (q.x, q.y), kind)]
    if name in ("CIRCLE", "ARC"):
        c = entity.dxf.center
        start = sweep = 0.0
        if name == "ARC":
            start = math.radians(entity.dxf.start_angle)
            sweep = (math.radians(entity.dxf.end_angle) - start) % (2 * math.pi)
        return [Arc((c.x, c.y), entity.dxf.radius, start, sweep or 2 * math.pi, kind)]
    if name in ("LWPOLYLINE", "POLYLINE"):
        parts = list(entity.virtual_entities())
        if len(parts) > 8 and all(e.dxftype() == "LINE" for e in parts):
            points = [(e.dxf.start.x, e.dxf.start.y) for e in parts]
            points.append((parts[-1].dxf.end.x, parts[-1].dxf.end.y))
            return [Freeform(tuple(points), kind)]
        return [c for e in parts for c in _curves(e, kind)]
    if name in ("SPLINE", "ELLIPSE"):
        return [Freeform(tuple((p.x, p.y) for p in entity.flattening(0.01)), kind)]
    return []


def _style(entity, doc, block=None):
    """HIDDEN, VISIBLE, or None for a line that is not an edge."""
    layer, style = entity.dxf.layer, entity.dxf.linetype
    if block is not None and layer == "0":  # takes on the layer of its block
        layer = block.dxf.layer
    if style.upper() == "BYLAYER" and layer in doc.layers:
        style = doc.layers.get(layer).dxf.linetype
    words = f"{style} {layer}".lower()
    if any(word in words for word in NOT_EDGES):
        return None
    return HIDDEN if "hidden" in words or "dash" in words else VISIBLE


def _entities(space, block=None):
    """Everything in the drawing, with blocks taken apart."""
    for entity in space:
        if entity.dxftype() == "INSERT":
            yield from _entities(entity.virtual_entities(), entity)
        else:
            yield entity, block


def _group(curves):
    """Curves whose boxes touch belong to the same view."""
    groups = []
    for curve in curves:
        box, members = _bounds(curve), [curve]
        while near := [g for g in groups if _touch(g[0], box)]:
            for other in near:
                groups.remove(other)
                box, members = _join([box, other[0]]), members + other[1]
        groups.append((box, members))
    return groups


def _without_border(curves):
    """Leave out straight lines that run along a whole side of the sheet."""
    while len(curves) > 4:
        left, low, right, high = _join(map(_bounds, curves))
        tol = 1e-3 * max(right - left, high - low)

        def is_side(c):
            x0, y0, x1, y1 = _bounds(c)
            across = x1 - x0 > right - left - tol and y1 - y0 < tol
            upright = y1 - y0 > high - low - tol and x1 - x0 < tol
            return isinstance(c, Line) and (
                across and min(y0 - low, high - y1) < tol
                or upright and min(x0 - left, right - x1) < tol
            )

        sides = [c for c in curves if is_side(c)]
        if len(sides) < 4:
            break
        curves = [c for c in curves if c not in sides]
    return curves


def _pick_views(groups):
    """The front, top and right view: three groups that line up as they should."""

    def same(a, b, n, tol):
        return abs(a[n] - b[n]) < tol and abs(a[n + 2] - b[n + 2]) < tol

    def extent(group):
        x0, y0, x1, y1 = group[0]
        return x1 - x0 + y1 - y0

    found = []
    largest = sorted(groups, key=extent, reverse=True)[:20]
    for front, top, right in itertools.permutations(largest, 3):
        f, t, r = front[0], top[0], right[0]
        tol = 1e-3 * max(f[2] - f[0], f[3] - f[1])
        if (
            t[1] > f[3] and same(f, t, 0, tol) and r[0] > f[2] and same(f, r, 1, tol)
            and abs((t[3] - t[1]) - (r[2] - r[0])) < tol
        ):
            found.append((front, top, right))
    return found


def read_dxf(path):
    import ezdxf

    try:
        doc = ezdxf.readfile(path)
    except FileNotFoundError:
        raise
    except (OSError, UnicodeDecodeError, ezdxf.DXFError) as error:
        raise ValueError("This is not a DXF file, or it is damaged.") from error
    curves = []
    for entity, block in _entities(doc.modelspace()):
        kind = _style(entity, doc, block)
        if kind is not None:
            curves += _curves(entity, kind)
    if not curves:
        raise ValueError("The DXF file has no lines or arcs in it.")
    groups = _group(_without_border(curves))
    views = _pick_views(groups)
    if not views:
        raise ValueError(
            f"Found {len(groups)} separate groups of lines, but no front, top and right view "
            "that line up. The top view must sit directly above the front view and the right "
            "view directly beside it, at the same scale and with a gap between them."
        )
    if len(views) > 1:
        raise ValueError("The drawing has more than one set of three views.")
    front, top, right = views[0]
    f, t, r = front[0], top[0], right[0]
    drawing = Drawing()
    for name, group, dx, dy in (
        ("front", front, 0, 0),
        ("top", top, 0, -t[1]),
        ("right", right, -r[0], 0),
    ):
        for curve in group[1]:
            drawing.add(name, _move(curve, dx, dy))
    return drawing


def _touch(a, b):
    return a[0] <= b[2] and b[0] <= a[2] and a[1] <= b[3] and b[1] <= a[3]
