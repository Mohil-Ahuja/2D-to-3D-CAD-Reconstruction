"""Reads and writes three-view drawings as DXF, in third-angle layout.

The top view sits above the front view and the right view sits to its right.
Hidden edges are on a layer or linetype whose name has "hidden" or "dash" in it.
"""

import math

from drawing2part.exact.drawing import HIDDEN, VIEWS, VISIBLE, Arc, Drawing, Freeform, Line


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


def read_dxf(path):
    import ezdxf

    doc = ezdxf.readfile(path)
    curves = []
    for entity in doc.modelspace():
        style = entity.dxf.linetype
        if style.upper() == "BYLAYER" and entity.dxf.layer in doc.layers:
            style = doc.layers.get(entity.dxf.layer).dxf.linetype
        words = f"{style} {entity.dxf.layer}".lower()
        kind = HIDDEN if "hidden" in words or "dash" in words else VISIBLE
        curves += _curves(entity, kind)
    if not curves:
        raise ValueError("The DXF file has no lines or arcs in it.")
    # Curves whose boxes touch belong to the same view.
    groups = []
    for curve in curves:
        box, members = _bounds(curve), [curve]
        for other in [g for g in groups if _touch(g[0], box)]:
            groups.remove(other)
            box, members = _join([box, other[0]]), members + other[1]
        groups.append((box, members))
    merged = True
    while merged:
        merged = False
        for i, a in enumerate(groups):
            for b in groups[i + 1:]:
                if _touch(a[0], b[0]):
                    groups.remove(a)
                    groups.remove(b)
                    groups.append((_join([a[0], b[0]]), a[1] + b[1]))
                    merged = True
                    break
            if merged:
                break
    if len(groups) != 3:
        raise ValueError(
            f"Expected 3 separate views (front, top and right) but found {len(groups)}. "
            "Remove borders, dimensions and notes, and leave a gap between the views."
        )
    front = min(groups, key=lambda g: g[0][0] + g[0][1])
    rest = [g for g in groups if g is not front]
    top = max(rest, key=lambda g: g[0][1])
    right = next(g for g in rest if g is not top)
    f, t, r = front[0], top[0], right[0]
    tol = 1e-3 * max(f[2] - f[0], f[3] - f[1])
    if abs(f[0] - t[0]) > tol or abs(f[2] - t[2]) > tol:
        raise ValueError("The top view must sit directly above the front view.")
    if abs(f[1] - r[1]) > tol or abs(f[3] - r[3]) > tol:
        raise ValueError("The right view must sit directly beside the front view.")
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
