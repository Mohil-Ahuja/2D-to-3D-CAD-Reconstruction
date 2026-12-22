"""Compares two drawings line by line."""

import itertools
import math

from drawing2part.exact.drawing import VIEWS, VISIBLE, Arc, Freeform, Line


def _sample(curve, count=9):
    steps = [(i + 0.5) / count for i in range(count)]
    if isinstance(curve, Line):
        return [
            tuple(a + (b - a) * t for a, b in zip(curve.p, curve.q)) for t in steps
        ]
    if isinstance(curve, Arc):
        return [curve.point(curve.start + curve.sweep * t) for t in steps]
    return list(curve.points[1:-1]) or list(curve.points)


def _to_segment(p, a, b):
    dx, dy = b[0] - a[0], b[1] - a[1]
    size = dx * dx + dy * dy
    t = max(0.0, min(1.0, ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / size)) if size else 0
    return math.hypot(p[0] - a[0] - t * dx, p[1] - a[1] - t * dy)


def distance(p, curve):
    if isinstance(curve, Line):
        return _to_segment(p, curve.p, curve.q)
    if isinstance(curve, Arc):
        x, y = p[0] - curve.center[0], p[1] - curve.center[1]
        if curve.contains_angle(math.atan2(y, x), 1e-6):
            return abs(math.hypot(x, y) - curve.radius)
        return min(math.dist(p, e) for e in curve.ends)
    return min(_to_segment(p, a, b) for a, b in zip(curve.points, curve.points[1:]))


def differences(wanted, got):
    """Lines that are in only one of two drawings, or visible in only one.

    Returns (view name, "missing" or "extra", curve) for each. Extra lines that `got`
    marks as optional do not count.
    """
    found = []
    for view in VIEWS:
        a, b = wanted.everything(view), got.everything(view)
        points = [p for c in a + b for p in _sample(c, 3)]
        if not points:
            continue
        size = max(max(q) - min(q) for q in zip(*points))
        spare = got.optional.get(view.name, [])
        for label, these, those, free in (("missing", a, b, []), ("extra", b, a, spare)):
            seen = [c for c in those if c.kind == VISIBLE]
            for curve in these:
                # Freeform curves can lie exactly on an edge at another depth, so only
                # their position is compared.
                loose = isinstance(curve, Freeform)  # these are approximations
                strict = curve.kind == VISIBLE and not loose
                others = seen if strict else those
                tol = (1e-3 if loose else 2e-4) * size
                for p in _sample(curve):
                    if not any(distance(p, o) < tol for o in itertools.chain(others, free)):
                        found.append((view.name, label, curve))
                        break
    return found
