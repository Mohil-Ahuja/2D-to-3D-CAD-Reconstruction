"""Joins pieces of the same line or circle, so only real corners cut the space."""

import math

from drawing2part.exact.drawing import HIDDEN, VISIBLE, Arc, Line

TURN = 2 * math.pi


def _union(spans, gap):
    out = []
    for a, b in sorted(spans):
        if out and a <= out[-1][1] + gap:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return out


def _minus(spans, holes, gap):
    for low, high in holes:
        spans = [
            part
            for a, b in spans
            for part in ((a, min(b, low)), (max(a, high), b))
            if part[1] - part[0] > gap
        ]
    return spans


def tidy(curves, tol):
    """The same picture with as few lines and arcs as possible.

    A hidden line under a visible one can't be seen, so it is dropped.
    """
    lines, circles = [], []  # [shape, {kind: spans}]
    for c in sorted(curves, key=lambda c: -_length(c)):
        if isinstance(c, Line):
            _add_line(lines, c, tol)
        else:
            _add_arc(circles, c, tol)
    out = []
    for (origin, way), spans in lines:
        for kind, (a, b) in _settle(spans, 3 * tol):
            p, q = (tuple(o + w * t for o, w in zip(origin, way)) for t in (a, b))
            out.append(Line(p, q, kind))
    for (center, radius), spans in circles:
        gap = 3 * tol / radius
        for kind, parts in spans.items():
            # Spans that pass the zero angle are cut there and joined again below.
            spans[kind] = [
                piece
                for a, b in parts
                for piece in ([(a, b)] if b <= TURN else [(a, TURN), (0.0, b - TURN)])
            ]
        for kind in (VISIBLE, HIDDEN):
            parts = [s for k, s in _settle(spans, gap) if k == kind]
            if len(parts) > 1 and parts[0][0] < gap and parts[-1][1] > TURN - gap:
                last = parts.pop()
                parts[0] = last[0], parts[0][1] + TURN
            for a, b in parts:
                full = b - a > TURN - 2 * gap
                out.append(Arc(center, radius, a, TURN if full else b - a, kind))
    return out


def _settle(spans, gap):
    seen = _union(spans.get(VISIBLE, []), gap)
    hidden = _minus(_union(spans.get(HIDDEN, []), gap), seen, gap)
    return [(VISIBLE, tuple(s)) for s in seen] + [(HIDDEN, tuple(s)) for s in sorted(hidden)]


def _length(c):
    return math.dist(c.p, c.q) if isinstance(c, Line) else c.radius * c.sweep


def _add_line(lines, c, tol):
    size = math.dist(c.p, c.q)
    if size < 3 * tol:
        return
    for (origin, way), spans in lines:
        along = [
            sum((t - o) * w for t, o, w in zip(p, origin, way)) for p in (c.p, c.q)
        ]
        off = [
            (p[0] - origin[0]) * way[1] - (p[1] - origin[1]) * way[0] for p in (c.p, c.q)
        ]
        if max(map(abs, off)) < tol:
            spans.setdefault(c.kind, []).append(tuple(sorted(along)))
            return
    way = tuple((b - a) / size for a, b in zip(c.p, c.q))
    lines.append(((c.p, way), {c.kind: [(0.0, size)]}))


def _add_arc(circles, c, tol):
    start = c.start % TURN
    span = start, start + min(c.sweep, TURN)
    for (center, radius), spans in circles:
        # CAD kernels often fit short arcs less exactly than whole circles.
        if math.dist(center, c.center) < 100 * tol and abs(radius - c.radius) < 100 * tol:
            spans.setdefault(c.kind, []).append(span)
            return
    circles.append(((c.center, c.radius), {c.kind: [span]}))
