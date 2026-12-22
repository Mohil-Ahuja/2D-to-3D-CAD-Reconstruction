"""Finds surfaces of revolution: cones, spheres and the round parts of tori.

They are not edge-on in any view, but a drawing still shows them. The same
profile appears in both views from the side, and a circle in the view along the
axis gives the centre.
"""

import math
from dataclasses import dataclass

import numpy as np

from drawing2part.exact.drawing import VIEWS, Arc, Line


class Profile:
    """The radius along an axis: a slanted line or a quarter of an arc at most."""

    def __init__(self, curve, low, high, side=0):
        self.curve, self.low, self.high, self.side = curve, low, high, side

    def radius(self, t):
        c = self.curve
        if isinstance(c, Arc):
            h = math.sqrt(max(0.0, c.radius**2 - (t - c.center[1]) ** 2))
            return c.center[0] + (h if self.side > 0 else -h)
        return c.p[0] + (c.q[0] - c.p[0]) * (t - c.p[1]) / (c.q[1] - c.p[1])

    def growth(self, t):
        """Change of the radius per step along the axis."""
        c = self.curve
        if isinstance(c, Arc):
            d = self.radius(t) - c.center[0]
            return -(t - c.center[1]) / d if d else math.inf
        return (c.q[0] - c.p[0]) / (c.q[1] - c.p[1])

    def where(self, r):
        """The place along the axis where the radius is r, or None."""
        ends = sorted((self.radius(self.low), self.radius(self.high)))
        if not ends[0] < r < ends[1]:
            return None
        c = self.curve
        if isinstance(c, Arc):
            h = math.sqrt(max(0.0, c.radius**2 - (r - c.center[0]) ** 2))
            above = self.low + self.high > 2 * c.center[1]
            return c.center[1] + (h if above else -h)
        return c.p[1] + (c.q[1] - c.p[1]) * (r - c.p[0]) / (c.q[0] - c.p[0])

    def matches(self, other, low, high, tol):
        return all(
            abs(self.radius(t) - other.radius(t)) < tol
            for t in (low + (high - low) * f for f in (0.1, 0.5, 0.9))
        )


@dataclass
class Ring:
    """A surface of revolution between two neighbouring grid planes."""

    axis: int
    center: tuple  # in the two other axes, in the order of the view along the axis
    profile: Profile
    certain: bool  # drawn on both sides in both views, with a circle at an end

    def offset(self, point):
        """Distance of a point (in three coordinates) from the axis."""
        a, b = (n for n in range(3) if n != self.axis)
        return math.hypot(point[a] - self.center[0], point[b] - self.center[1])

    def inside(self, point):
        return self.offset(point) < self.profile.radius(point[self.axis])

    def gap(self, point):
        return self.offset(point) - self.profile.radius(point[self.axis])

    def mask(self, ticks):
        """`inside` for every point of a grid."""
        first, second = (n for n in range(3) if n != self.axis)
        place = [[len(t) if n == m else 1 for m in range(3)] for n, t in enumerate(ticks)]
        x = (ticks[first] - self.center[0]).reshape(place[first])
        y = (ticks[second] - self.center[1]).reshape(place[second])
        reach = np.array([self.profile.radius(t) for t in ticks[self.axis]])
        return np.hypot(x, y) < reach.reshape(place[self.axis])

    def reaches(self, low, width):
        """True if the surface passes through a grid box between its two planes."""
        near = far = 0.0
        for c, n in zip(self.center, (n for n in range(3) if n != self.axis)):
            a, b = low[n] - c, low[n] + width[n] - c
            near += max(a, -b, 0.0) ** 2
            far += max(-a, b) ** 2
        p = self.profile
        radii = sorted((p.radius(p.low), p.radius(p.high)))
        return near < radii[1] ** 2 and far > radii[0] ** 2

    def meets(self, view, point, direction):
        """Where a line of sight crosses the surface, as (depth, angle) pairs."""
        profile = self.profile
        place, move = [0.0] * 3, [0.0] * 3
        place[view.u], place[view.v] = point
        move[view.u], move[view.v] = direction
        first, second = (n for n in range(3) if n != self.axis)
        if view.depth == self.axis:
            x, y = place[first] - self.center[0], place[second] - self.center[1]
            r = math.hypot(x, y)
            t = profile.where(r)
            if t is None:
                return []
            outward = (x * move[first] + y * move[second]) / r
            growth = profile.growth(t)
            return [(t, math.atan(outward / growth) if growth else math.pi / 2)]
        t = place[self.axis]
        if not profile.low < t < profile.high:
            return []
        side = second if view.depth == first else first
        off = place[side] - self.center[side == second]
        r = profile.radius(t)
        if r <= abs(off):
            return []
        half = math.sqrt(r * r - off * off)
        rate = (r * profile.growth(t) * move[self.axis] - off * move[side]) / half
        middle = self.center[view.depth == second]
        return [(middle - half, math.atan(-rate)), (middle + half, math.atan(rate))]


def _profiles(curves, axis_is_v, middle, tol):
    """The slanted lines and arcs of a side view, as radii around `middle`."""
    found = []  # (sign, profile)

    def flip(p, sign):
        b, t = p if axis_is_v else (p[1], p[0])
        return sign * (b - middle), t

    for c in curves:
        if isinstance(c, Line):
            if min(abs(c.p[0] - c.q[0]), abs(c.p[1] - c.q[1])) < tol:
                continue
            sign = 1 if sum(flip(c.p, 1)[:1] + flip(c.q, 1)[:1]) > 0 else -1
            p, q = flip(c.p, sign), flip(c.q, sign)
            if min(p[0], q[0]) > -5 * tol:
                low, high = sorted((p[1], q[1]))
                found.append((sign, Profile(Line(p, q, 0), low, high)))
            continue
        for quarter in range(4):
            begin, middle_angle = quarter * math.pi / 2, (quarter + 0.5) * math.pi / 2
            spans = _overlap(c, begin)
            for a, b in spans:
                p, q = c.point(a), c.point(b)
                if math.dist(p, q) < 10 * tol:
                    continue
                m = c.point((a + b) / 2)
                sign = 1 if flip(m, 1)[0] > 0 else -1
                p, q, center = flip(p, sign), flip(q, sign), flip(c.center, sign)
                if min(p[0], q[0]) < -5 * tol:
                    continue
                low, high = sorted((p[1], q[1]))
                side = 1 if flip(m, sign)[0] > center[0] else -1
                arc = Arc(center, c.radius, 0.0, 2 * math.pi, 0)
                found.append((sign, Profile(arc, low, high, side)))
    return found


def _overlap(arc, begin):
    """The parts of an arc in the quarter turn that starts at angle `begin`."""
    full, quarter = 2 * math.pi, math.pi / 2
    start = (arc.start - begin) % full
    end = start + arc.sweep
    parts = []
    for turn in (0.0, full):
        a, b = max(start, turn), min(end, turn + quarter)
        if b - a > 1e-9:
            parts.append((begin + a, begin + b))
    return parts


def _circles(curves, center, tol):
    """Radii of the complete circles around a point."""
    radii = {}
    for c in curves:
        if isinstance(c, Arc) and math.dist(c.center, center) < 5 * tol:
            for r in radii:
                if abs(r - c.radius) < 5 * tol:
                    radii[r].append(c)
                    break
            else:
                radii[c.radius] = [c]
    angles = [(n + 0.37) * math.pi / 24 for n in range(48)]
    return [
        r for r, arcs in radii.items()
        if all(any(a.contains_angle(x) for a in arcs) for x in angles)
    ]


class Candidate:
    """A profile that both side views show at the same distance from a centre."""

    def __init__(self, axis, center, profile, evidence, circles, low, high):
        self.axis, self.center, self.profile = axis, center, profile
        self.evidence, self.circles = evidence, circles
        self.low, self.high = low, high

    def cuts(self, tol):
        """Places along the axis that must be grid planes."""
        places = [self.low, self.high]
        for r in self.circles:
            t = self.profile.where(r)
            if t is not None:
                places.append(t)
        return places

    def ring(self, low, high, tol):
        """The part between two grid planes, or None."""
        if low < self.low - 5 * tol or high > self.high + 5 * tol:
            return None
        profile = Profile(self.profile.curve, low, high, self.profile.side)
        shown = all(
            any(
                p.low < low + 5 * tol and p.high > high - 5 * tol
                and p.matches(profile, low, high, 20 * tol)
                for p in group
            )
            for group in self.evidence
        )
        ends = self.profile.radius(self.low), self.profile.radius(self.high)
        circle = any(abs(r - e) < 20 * tol for r in self.circles for e in ends)
        return Ring(self.axis, self.center, profile, shown and circle)


def find_candidates(drawing, tol):
    found = []
    for along in VIEWS:
        axis = along.depth
        sides = [v for v in VIEWS if v is not along]
        centers = []
        for c in drawing.curves(along):
            if isinstance(c, Arc) and all(math.dist(c.center, o) > 5 * tol for o in centers):
                centers.append(c.center)
        for center in centers:
            circles = _circles(drawing.curves(along), center, tol)
            views = []
            for v in sides:
                other = v.u if v.v == axis else v.v
                middle = center[0] if other == along.u else center[1]
                views.append(_profiles(drawing.curves(v), v.v == axis, middle, tol))
            evidence = [[p for s, p in view if s == sign] for view in views for sign in (1, -1)]
            here = []
            for _, p in views[0]:
                for _, q in views[1]:
                    low, high = max(p.low, q.low), min(p.high, q.high)
                    if high - low < 10 * tol or not p.matches(q, low, high, 20 * tol):
                        continue
                    if any(
                        h.low < low + 5 * tol and h.high > high - 5 * tol
                        and h.profile.matches(p, low, high, 20 * tol)
                        for h in here
                    ):
                        continue
                    here.append(Candidate(axis, center, p, evidence, circles, low, high))
            found += here
    return _one_axis_per_sphere(found, tol)


def _one_axis_per_sphere(candidates, tol):
    """A sphere looks turned around every axis; keep the one that shows the most."""
    spheres, kept = [], []
    for c in candidates:
        curve = c.profile.curve
        if not isinstance(curve, Arc) or abs(curve.center[0]) > 10 * tol:
            kept.append(c)
            continue
        place = [0.0] * 3
        a, b = (n for n in range(3) if n != c.axis)
        place[a], place[b], place[c.axis] = *c.center, curve.center[1]
        for known, radius, axes in spheres:
            if math.dist(known, place) < 20 * tol and abs(radius - curve.radius) < 20 * tol:
                axes.setdefault(c.axis, []).append(c)
                break
        else:
            spheres.append((place, curve.radius, {c.axis: [c]}))
    for _, _, axes in spheres:
        kept += max(axes.values(), key=lambda group: (
            any(abs(r - group[0].profile.curve.radius) < 20 * tol for r in group[0].circles),
            sum(c.high - c.low for c in group),
        ))
    return kept


def silhouettes(ring, view):
    """The two lines or arcs where a view sees the ring edge-on."""
    profile = ring.profile
    other = view.u if view.v == ring.axis else view.v
    first, _ = (n for n in range(3) if n != ring.axis)
    middle = ring.center[other != first]
    low, high = profile.low, profile.high
    out = []
    for sign in (1, -1):
        def place(r, t, sign=sign):
            b = middle + sign * r
            return (b, t) if view.v == ring.axis else (t, b)

        p, q = place(profile.radius(low), low), place(profile.radius(high), high)
        if isinstance(profile.curve, Line):
            out.append(Line(p, q, 0))
            continue
        center = place(*profile.curve.center)
        a, b = (math.atan2(e[1] - center[1], e[0] - center[0]) for e in (p, q))
        sweep = (b - a) % (2 * math.pi)
        if sweep > math.pi:
            a, sweep = b, 2 * math.pi - sweep
        out.append(Arc(center, profile.curve.radius, a, sweep, 0))
    return out
