"""Finds flat faces that no view shows edge-on, such as a cut-off corner.

The edges of such a face are still drawn. Points and lines that all three views
agree on give a wire frame in space, and a face is a loop of it in one plane.
"""

import itertools
import math
from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from drawing2part.exact.drawing import VIEWS, Line

MOST_POINTS, MOST_FACES = 600, 80


@dataclass
class Slope:
    """Part of a tilted plane: the points where `normal` · p equals `offset`."""

    normal: tuple  # unit length
    offset: float
    low: tuple  # the box around the face
    high: tuple

    def inside(self, point):
        return sum(n * p for n, p in zip(self.normal, point)) < self.offset

    def gap(self, point):
        return sum(n * p for n, p in zip(self.normal, point)) - self.offset

    def mask(self, ticks):
        """`inside` for every point of a grid."""
        x, y, z = np.meshgrid(*ticks, indexing="ij")
        a, b, c = self.normal
        return a * x + b * y + c * z < self.offset

    def reaches(self, low, width):
        """True if the face passes through a grid box."""
        if any(
            v + w / 2 < a or v + w / 2 > b
            for v, w, a, b in zip(low, width, self.low, self.high)
        ):
            return False
        middle = sum(n * (v + w / 2) for n, v, w in zip(self.normal, low, width))
        reach = sum(abs(n) * w / 2 for n, w in zip(self.normal, width))
        return abs(middle - self.offset) < reach * (1 - 1e-6)

    def meets(self, view, point, direction):
        """Where a line of sight crosses the face, as (depth, angle) pairs."""
        n, u, v, d = self.normal, view.u, view.v, view.depth
        depth = (self.offset - n[u] * point[0] - n[v] * point[1]) / n[d]
        at = {u: point[0], v: point[1], d: depth}
        if any(not self.low[a] < at[a] < self.high[a] for a in range(3)):
            return []
        return [(depth, math.atan(-(n[u] * direction[0] + n[v] * direction[1]) / n[d]))]


def _points(corners, tol):
    """The points in space that are a corner in every view."""
    front, top, right = (corners[v.name] for v in VIEWS)

    def close(a, b):
        return abs(a - b) < 5 * tol

    across = defaultdict(list)
    for y, z in right:
        across[round(y / (50 * tol))].append((y, z))
    found = []
    for x, y in top:
        n = round(y / (50 * tol))
        heights = [z for k in (n - 1, n, n + 1) for b, z in across.get(k, ()) if close(b, y)]
        for a, z in front:
            if close(a, x) and any(close(z, h) for h in heights):
                found.append((x, y, z))
    return found


def _is_covered(lines, p, q, tol):
    """True if drawn lines cover the segment from p to q without a gap."""
    size = math.dist(p, q)
    if size < 5 * tol:
        return True
    ex, ey = (q[0] - p[0]) / size, (q[1] - p[1]) / size
    spans = []
    for line in lines:
        places = []
        for a, b in (line.p, line.q):
            if abs((a - p[0]) * ey - (b - p[1]) * ex) > 5 * tol:
                break
            places.append((a - p[0]) * ex + (b - p[1]) * ey)
        else:
            spans.append(sorted(places))
    reached = 0.0
    for a, b in sorted(spans):
        if a > reached + 5 * tol:
            break
        reached = max(reached, b)
    return reached > size - 5 * tol


def _edges(points, lines, tol):
    """Pairs of points that are joined by a line in every view."""
    space = np.array(points)
    joined = defaultdict(dict)  # (view, end, end) -> covered or not

    def covered(view, i, j):
        ends = sorted(tuple(round(points[n][a] / tol) for a in (view.u, view.v)) for n in (i, j))
        known = joined[view.name]
        if tuple(ends) not in known:
            p, q = ((points[n][view.u], points[n][view.v]) for n in (i, j))
            known[tuple(ends)] = _is_covered(lines[view.name], p, q, tol)
        return known[tuple(ends)]

    found = []
    for i, j in itertools.combinations(range(len(points)), 2):
        if not all(covered(v, i, j) for v in VIEWS):
            continue
        step = space[j] - space[i]
        along = (space - space[i]) @ step / (step @ step)
        off = np.linalg.norm(space - space[i] - np.outer(along, step), axis=1)
        if not ((off < 5 * tol) & (along > 1e-6) & (along < 1 - 1e-6)).any():
            found.append((i, j))
    return found


def _loops(edges):
    """Groups of connected edges without loose ends."""
    around = defaultdict(set)
    for i, j in edges:
        around[i].add(j)
        around[j].add(i)
    loose = [n for n, others in around.items() if len(others) < 2]
    while loose:
        n = loose.pop()
        for other in around.pop(n, ()):
            around[other].discard(n)
            if len(around[other]) == 1:
                loose.append(other)
    left = {n for n, others in around.items() if others}
    while left:
        group, queue = set(), [next(iter(left))]
        while queue:
            n = queue.pop()
            if n not in group:
                group.add(n)
                queue += around[n]
        left -= group
        yield group


def find_slopes(drawing, corners, tol):
    """The tilted faces that a drawing may show.

    `corners` has the ends and crossings of the drawn lines in each view.
    """
    lines = {
        v.name: [c for c in drawing.curves(v) if isinstance(c, Line)] for v in VIEWS
    }
    # The edges of a tilted face are slanted in every view.
    for view in VIEWS:
        if not any(
            min(abs(c.p[0] - c.q[0]), abs(c.p[1] - c.q[1])) > 5 * tol for c in lines[view.name]
        ):
            return []
    points = _points(corners, tol)
    if len(points) > MOST_POINTS:
        return []
    edges = _edges(points, lines, tol)
    space = np.array(points)
    at = defaultdict(list)
    for i, j in edges:
        at[i].append(j)
        at[j].append(i)
    planes = {}
    size = float(np.ptp(space, axis=0).max()) if points else 0.0
    for n, others in at.items():
        for a, b in itertools.combinations(others, 2):
            normal = np.cross(space[a] - space[n], space[b] - space[n])
            length = np.linalg.norm(normal)
            sides = np.linalg.norm(space[a] - space[n]) * np.linalg.norm(space[b] - space[n])
            if length < 1e-4 * sides:
                continue
            normal /= length
            if np.abs(normal).min() < 1e-4:
                continue  # edge-on in some view
            normal *= np.sign(normal[0])
            offset = float(normal @ space[n])
            planes[tuple(np.round(normal, 5)), round(offset / (1e-5 * size))] = normal, offset
    found = []
    for normal, offset in planes.values():
        on = np.abs(space @ normal - offset) < 20 * tol
        for group in _loops([(i, j) for i, j in edges if on[i] and on[j]]):
            corner = space[sorted(group)]
            slope = Slope(
                tuple(map(float, normal)), offset,
                tuple(map(float, corner.min(axis=0))), tuple(map(float, corner.max(axis=0))),
            )
            if not any(
                math.dist((*slope.normal, slope.offset / size), (*f.normal, f.offset / size))
                < 1e-4
                and math.dist(slope.low, f.low) + math.dist(slope.high, f.high) < 50 * tol
                for f in found
            ):
                found.append(slope)
    return found if len(found) <= MOST_FACES else []
