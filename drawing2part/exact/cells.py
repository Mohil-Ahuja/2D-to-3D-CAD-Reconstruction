"""Splits space into cells that a drawing says are either all solid or all empty.

Every face that is seen edge-on is drawn as a line, so a part whose faces are
all edge-on in some view can only change from solid to empty along the drawn
lines. Extruding those lines through space gives the cells. Cones, spheres and
other surfaces of revolution cut the cells further, and so do tilted flat faces.
"""

import functools
import itertools
import math
from bisect import bisect_right
from collections import defaultdict

import numpy as np

from drawing2part.exact.drawing import VIEWS, Arc, Drawing, Line
from drawing2part.exact.revolve import find_candidates, silhouettes
from drawing2part.exact.tidy import tidy
from drawing2part.exact.tilt import find_slopes


WHOLE = ((), (), (), ())  # the signature of a box that nothing crosses


class Piece:
    """Part of a slanted line or arc that crosses one grid box from side to side."""

    __slots__ = ("curve", "lo", "hi", "rising", "upper", "right", "status", "mid", "extruded")

    def __init__(self, curve, p, q, mid, status):
        if p[0] > q[0]:
            p, q = q, p
        self.curve, self.lo, self.hi, self.mid, self.status = curve, p, q, mid, status
        self.rising = q[1] > p[1]
        self.extruded = True  # False if only a surface of revolution explains it
        if isinstance(curve, Arc):
            self.upper = mid[1] > curve.center[1]
            self.right = mid[0] > curve.center[0]

    def at(self, axis, value):
        """The other coordinate where coordinate `axis` equals `value`."""
        c = self.curve
        if isinstance(c, Arc):
            h = math.sqrt(max(0.0, c.radius**2 - (value - c.center[axis]) ** 2))
            positive = self.upper if axis == 0 else self.right
            return c.center[1 - axis] + (h if positive else -h)
        d = c.q[axis] - c.p[axis]
        return c.p[1 - axis] + (c.q[1 - axis] - c.p[1 - axis]) * (value - c.p[axis]) / d

    def slope(self, axis, value):
        """Rate of change of the other coordinate as coordinate `axis` grows."""
        c = self.curve
        if isinstance(c, Arc):
            d = self.at(axis, value) - c.center[1 - axis]
            return -(value - c.center[axis]) / d if d else math.inf
        return (c.q[1 - axis] - c.p[1 - axis]) / (c.q[axis] - c.p[axis])

    def spans(self, axis, value):
        low, high = sorted((self.lo[axis], self.hi[axis]))
        return low < value < high

    def gap(self, u, v):
        """Distance of a point from the whole line or circle, with a sign."""
        c = self.curve
        if isinstance(c, Arc):
            return math.dist((u, v), c.center) - c.radius
        x, y = c.q[0] - c.p[0], c.q[1] - c.p[1]
        return ((u - c.p[0]) * y - (v - c.p[1]) * x) / math.hypot(x, y)

    def above(self, u, v):
        if u <= self.lo[0]:
            return self.rising
        if u >= self.hi[0]:
            return not self.rising
        return v > self.at(0, u)

    def mask(self, us, vs):
        """`above` for every point of a grid."""
        c = self.curve
        if isinstance(c, Arc):
            h = np.sqrt(np.maximum(0.0, c.radius**2 - (us - c.center[0]) ** 2))
            at = c.center[1] + (h if self.upper else -h)
        else:
            at = c.p[1] + (c.q[1] - c.p[1]) * (us - c.p[0]) / (c.q[0] - c.p[0])
        table = vs[None, :] > at[:, None]
        table[us <= self.lo[0]] = self.rising
        table[us >= self.hi[0]] = not self.rising
        return table


def _crossings(a, b, tol):
    """Points where two curves meet, ends included."""
    if isinstance(a, Arc) and isinstance(b, Line):
        a, b = b, a
    if isinstance(a, Line):
        dx, dy = a.q[0] - a.p[0], a.q[1] - a.p[1]
        size = math.hypot(dx, dy)
        dx, dy = dx / size, dy / size
        if isinstance(b, Line):
            ex, ey = b.q[0] - b.p[0], b.q[1] - b.p[1]
            other = math.hypot(ex, ey)
            ex, ey = ex / other, ey / other
            cross = dx * ey - dy * ex
            if abs(cross) < 1e-9:
                return []
            wx, wy = b.p[0] - a.p[0], b.p[1] - a.p[1]
            s, t = (wx * ey - wy * ex) / cross, (wx * dy - wy * dx) / cross
            if -tol <= s <= size + tol and -tol <= t <= other + tol:
                return [(a.p[0] + s * dx, a.p[1] + s * dy)]
            return []
        wx, wy = b.center[0] - a.p[0], b.center[1] - a.p[1]
        along, off = wx * dx + wy * dy, wx * dy - wy * dx
        if abs(off) > b.radius + tol:
            return []
        half = math.sqrt(max(0.0, b.radius**2 - off**2))
        found = []
        for s in (along - half, along + half):
            if -tol <= s <= size + tol:
                x, y = a.p[0] + s * dx, a.p[1] + s * dy
                angle = math.atan2(y - b.center[1], x - b.center[0])
                if b.contains_angle(angle, tol / b.radius):
                    found.append((x, y))
        return found
    dx, dy = b.center[0] - a.center[0], b.center[1] - a.center[1]
    gap = math.hypot(dx, dy)
    if gap < tol or gap > a.radius + b.radius + tol or gap < abs(a.radius - b.radius) - tol:
        return []
    along = (gap**2 + a.radius**2 - b.radius**2) / (2 * gap)
    half = math.sqrt(max(0.0, a.radius**2 - along**2))
    dx, dy = dx / gap, dy / gap
    found = []
    for s in (half, -half):
        x = a.center[0] + along * dx - s * dy
        y = a.center[1] + along * dy + s * dx
        if all(
            c.contains_angle(math.atan2(y - c.center[1], x - c.center[0]), tol / c.radius)
            for c in (a, b)
        ):
            found.append((x, y))
    return found


def _meeting_point(one, two, point, size):
    """The point on both of two surfaces that is close to a given point, or None."""

    def gaps(p):
        return np.array([
            s.gap(p[grid.view.u], p[grid.view.v]) if grid else s.gap(p)
            for grid, s in (one, two)
        ])

    p, step = np.array(point), 1e-6 * size
    for _ in range(12):
        off = gaps(p)
        if np.abs(off).max() < 1e-9 * size:
            break
        slopes = np.array([
            (gaps(p + move) - gaps(p - move)) / (2 * step) for move in np.eye(3) * step
        ]).T
        p = p - np.linalg.lstsq(slopes, off, rcond=1e-6)[0]
    else:
        return None
    return p.tolist() if math.dist(p, point) < size / 4 else None


def _is_straight(curve, tol):
    return isinstance(curve, Line) and (
        abs(curve.p[0] - curve.q[0]) < tol or abs(curve.p[1] - curve.q[1]) < tol
    )

# Where to look for neighbours across a grid plane, as fractions of a box.
FEW = [[0.0317, 0.2681, 0.5119, 0.7643, 0.9703], [0.0409, 0.2333, 0.4871, 0.7727, 0.9587]]
MANY = [[(n + shift) / 16 for n in range(16)] for shift in (0.507, 0.451)]


class ViewGrid:
    """One view cut up by the grid lines of its two axes."""

    def __init__(self, view, curves, grid, tol, round_edges=(), freeform=()):
        self.view, self.tol, self.freeform = view, tol, freeform
        self.lines = (grid[view.u], grid[view.v])
        self.known = {}  # point -> its box and signature
        self.pieces = defaultdict(list)  # box -> pieces
        # walls[a][i, k]: what is drawn on grid line i of axis a, interval k.
        self.walls = (defaultdict(int), defaultdict(int))
        self.hits = (defaultdict(set), defaultdict(set))
        for curve in curves:
            if _is_straight(curve, tol):
                self._add_wall(curve)
            else:
                self._add_pieces(curve)
        for curve, certain in round_edges:
            self._add_pieces(curve, not certain)
        for (i, k), pieces in self.pieces.items():
            for piece in pieces:
                for u, v in (piece.lo, piece.hi):
                    for axis, at, along in ((0, u, v), (1, v, u)):
                        n = (i, k)[axis]
                        for g in (n, n + 1):
                            if abs(self.lines[axis][g] - at) < tol:
                                self.hits[axis][g, (k, i)[axis]].add(along)

    def nearest(self, axis, value):
        lines = self.lines[axis]
        i = bisect_right(lines, value)
        options = [j for j in (i - 1, i) if 0 <= j < len(lines)]
        return min(options, key=lambda j: abs(lines[j] - value))

    def interval(self, axis, value):
        return bisect_right(self.lines[axis], value) - 1

    def _add_wall(self, line):
        axis = 0 if abs(line.p[0] - line.q[0]) < self.tol else 1
        i = self.nearest(axis, line.p[axis])
        a, b = sorted(self.nearest(1 - axis, t[1 - axis]) for t in (line.p, line.q))
        for k in range(a, b):
            self.walls[axis][i, k] = max(self.walls[axis][i, k], line.kind)

    def _snap(self, point):
        """Move a point onto grid lines that it is meant to be on."""
        out = []
        for axis, value in enumerate(point):
            line = self.lines[axis][self.nearest(axis, value)]
            out.append(line if abs(line - value) < 5 * self.tol else value)
        return tuple(out)

    def _add_pieces(self, curve, extruded=None):
        if isinstance(curve, Line):
            cuts = [0.0, 1.0]
            for axis in (0, 1):
                d = curve.q[axis] - curve.p[axis]
                cuts += [(g - curve.p[axis]) / d for g in self.lines[axis]]
            cuts = [t for t in cuts if 0 <= t <= 1]

            def point(t):
                return tuple(a + (b - a) * t for a, b in zip(curve.p, curve.q))

        else:
            cuts = [0.0, curve.sweep]
            for axis in (0, 1):
                for g in self.lines[axis]:
                    c = (g - curve.center[axis]) / curve.radius
                    if abs(abs(c) - 1) < 10 * self.tol / curve.radius:
                        c = round(c)  # the grid line touches the curve
                    elif abs(c) > 1:
                        continue
                    if axis == 0:
                        angles = (math.acos(c), -math.acos(c))
                    else:
                        angles = (math.asin(c), math.pi - math.asin(c))
                    for angle in angles:
                        turn = (angle - curve.start) % (2 * math.pi)
                        if turn <= curve.sweep:
                            cuts.append(turn)

            def point(t):
                return curve.point(curve.start + t)

        cuts.sort()
        for a, b in zip(cuts, cuts[1:]):
            p, q = self._snap(point(a)), self._snap(point(b))
            if math.dist(p, q) < 3 * self.tol:
                continue
            mid = point((a + b) / 2)
            box = self.interval(0, mid[0]), self.interval(1, mid[1])
            if not all(0 <= b < len(g) - 1 for b, g in zip(box, self.lines)):
                continue
            for known in self.pieces[box]:
                if math.dist(known.mid, mid) < 5 * self.tol:
                    known.status = max(known.status, curve.kind)
                    known.extruded &= extruded is not False
                    break
            else:
                piece = Piece(curve, p, q, mid, curve.kind)
                piece.extruded = extruded is None
                self.pieces[box].append(piece)

    def outside(self):
        """The boxes that no line separates from the space around the view."""
        shape = [len(lines) - 1 for lines in self.lines]
        found = np.zeros(shape, bool)
        blocked = {box for box, pieces in self.pieces.items() if pieces}
        for curve in self.freeform:
            for a, b in zip(curve.points, curve.points[1:]):
                for t in np.linspace(0, 1, 12):
                    u, v = (x + (y - x) * t for x, y in zip(a, b))
                    for i, j in itertools.product((-20, 20), repeat=2):
                        at = u + i * self.tol, v + j * self.tol
                        blocked.add((self.interval(0, at[0]), self.interval(1, at[1])))
        queue = []
        for axis in (0, 1):
            for k in range(shape[1 - axis]):
                for n, wall in ((0, 0), (shape[axis] - 1, shape[axis])):
                    if not self.walls[axis].get((wall, k)):
                        queue.append((n, k) if axis == 0 else (k, n))
        while queue:
            box = queue.pop()
            if found[box] or box in blocked:
                continue
            found[box] = True
            for axis in (0, 1):
                for step in (-1, 1):
                    n = box[axis] + step
                    wall = max(box[axis], n), box[1 - axis]
                    if 0 <= n < shape[axis] and not self.walls[axis].get(wall):
                        queue.append((n, box[1]) if axis == 0 else (box[0], n))
        return found

    def crosses(self, box):
        """True if an extruded line or arc runs through a box."""
        return any(p.extruded for p in self.pieces.get(box, ()))

    def signature(self, box, u, v):
        """Which side of each piece in the box a point is on."""
        pieces = self.pieces.get(box)
        if not pieces:
            return ()
        # Many points in space share a place in the view.
        known = self.known.get((u, v))
        if known is None or known[0] != box:
            known = box, tuple(p.above(u, v) for p in pieces if p.extruded)
            self.known[u, v] = known
        return known[1]

    def region(self, u, v):
        """The box and signature at a point, or None outside the grid."""
        box = self.interval(0, u), self.interval(1, v)
        if not all(0 <= b < len(g) - 1 for b, g in zip(box, self.lines)):
            return None
        return box, self.signature(box, u, v)

    def fragments(self):
        """Every bit of grid line or curve: (points, normal, status, ends, piece)."""
        for axis in (0, 1):
            along = self.lines[1 - axis]
            for i, at in enumerate(self.lines[axis]):
                for k in range(len(along) - 1):
                    stops = sorted({along[k], along[k + 1], *self.hits[axis].get((i, k), ())})
                    status = self.walls[axis].get((i, k), 0)
                    for a, b in zip(stops, stops[1:]):
                        if b - a < 3 * self.tol:
                            continue

                        def place(t, at=at, axis=axis):
                            return (at, t) if axis == 0 else (t, at)

                        yield (
                            [place(a + (b - a) * f) for f in (0.31, 0.5, 0.73)],
                            (1.0, 0.0) if axis == 0 else (0.0, 1.0),
                            status,
                            (place(a), place(b)),
                            None,
                        )
        for pieces in self.pieces.values():
            for piece in pieces:
                s = piece.slope(0, piece.mid[0])
                if math.isinf(s):
                    normal = (1.0, 0.0)
                else:
                    size = math.hypot(s, 1)
                    normal = (-s / size, 1 / size)
                yield [piece.mid], normal, piece.status, (piece.lo, piece.hi), piece


class Cells:
    """The cells of a drawing, with cells that must match already merged."""

    def __init__(self, drawing):
        curves = [c for v in VIEWS for c in drawing.curves(v)]
        ends = [p for c in curves for p in ((c.p, c.q) if isinstance(c, Line) else c.ends)]
        size = max(max(p) - min(p) for p in zip(*ends))
        freeform = drawing.freeform
        drawing = Drawing(*(tidy(drawing.curves(v), 1e-7 * size) for v in VIEWS))
        points = defaultdict(list)
        for view in VIEWS:
            for c in drawing.curves(view):
                for p in (c.p, c.q) if isinstance(c, Line) else c.ends:
                    points[view.u].append(p[0])
                    points[view.v].append(p[1])
        self.size = max(max(v) - min(v) for v in points.values())
        self.tol = tol = 1e-7 * self.size
        corners = {}
        for view in VIEWS:
            curves = drawing.curves(view)
            spots = [p for c in curves for p in ((c.p, c.q) if isinstance(c, Line) else c.ends)]
            for i, c in enumerate(curves):
                if isinstance(c, Arc):
                    for n in range(4):
                        if c.contains_angle(n * math.pi / 2):
                            x, y = c.point(n * math.pi / 2)
                            if n % 2 == 0:
                                points[view.u].append(x)
                            else:
                                points[view.v].append(y)
                for d in curves[:i]:
                    found = _crossings(c, d, tol)
                    spots += found
                    if _is_straight(c, tol) and _is_straight(d, tol):
                        continue
                    for x, y in found:
                        points[view.u].append(x)
                        points[view.v].append(y)
            names = {tuple(round(a / (10 * tol)) for a in p): p for p in spots}
            corners[view.name] = list(names.values())
        self.full_circles = {
            v.name: [
                (*c.center, c.radius) for c in drawing.curves(v)
                if isinstance(c, Arc) and c.sweep > 2 * math.pi - 1e-6
            ]
            for v in VIEWS
        }
        self.slopes = find_slopes(drawing, corners, tol)
        candidates = find_candidates(drawing, tol)
        for c in candidates:
            points[c.axis] += c.cuts(tol)
        self.grid = {}
        for axis, values in points.items():
            values.sort()
            groups = [[values[0]]]
            for value in values[1:]:
                if value - groups[-1][-1] < 5 * tol:
                    groups[-1].append(value)
                else:
                    groups.append([value])
            self.grid[axis] = [sum(g) / len(g) for g in groups]
        self.rings = {}  # (axis, interval) -> surfaces of revolution
        for axis, lines in self.grid.items():
            for n, (low, high) in enumerate(zip(lines, lines[1:])):
                rings = []
                for c in candidates:
                    ring = c.ring(low, high, tol) if c.axis == axis else None
                    if ring and not any(
                        math.dist(ring.center, r.center) < 5 * tol
                        and ring.profile.matches(r.profile, low, high, 20 * tol)
                        for r in rings
                    ):
                        rings.append(ring)
                if rings:
                    self.rings[axis, n] = rings
        self.views = []
        for v in VIEWS:
            edges = [
                (curve, ring.certain)
                for rings in self.rings.values()
                for ring in rings
                if ring.axis != v.depth
                for curve in silhouettes(ring, v)
            ]
            free = freeform.get(v.name, ())
            self.views.append(ViewGrid(v, drawing.curves(v), self.grid, tol, edges, free))
        self.circles = {
            (c.axis, c.center): c.circles for c in candidates
        }  # full circles around the axis of a surface of revolution
        self.parent = {None: None}  # None stands for the empty space outside
        self.volume = defaultdict(float)
        self.sample = {}  # a point in each cell
        self.creases = []  # (point, the four cells around it)
        self._sort_boxes()
        self._fill()
        self._merge()

    def _sort_boxes(self):
        """Note for every box what crosses it, and which boxes are surely empty."""
        self.shape = tuple(len(self.grid[a]) - 1 for a in range(3))
        self.crossed = {}  # box -> round and tilted faces in it, for boxes not in one piece
        busy = np.zeros(self.shape, bool)
        self.void = np.zeros(self.shape, bool)
        for g in self.views:
            shape = [1, 1, 1]
            shape[g.view.u], shape[g.view.v] = self.shape[g.view.u], self.shape[g.view.v]
            self.void |= g.outside().reshape(shape)
            table = np.zeros((shape[g.view.u], shape[g.view.v]), bool)
            for box in g.pieces:
                table[box] = g.crosses(box)
            busy |= table.reshape(shape)
        for box in np.argwhere(busy):
            self.crossed[tuple(map(int, box))] = []
        surfaces = [
            ([(n,) if a == axis else range(self.shape[a]) for a in range(3)], rings)
            for (axis, n), rings in self.rings.items()
        ]
        if self.slopes:
            surfaces.append(([range(n) for n in self.shape], self.slopes))
        for ranges, group in surfaces:
            for box in itertools.product(*ranges):
                low = [self.grid[a][box[a]] for a in range(3)]
                width = [self.grid[a][box[a] + 1] - low[a] for a in range(3)]
                near = [s for s in group if s.reaches(low, width)]
                if near:
                    self.crossed.setdefault(box, []).extend(near)

    def plain(self, view, u, v):
        """True if a line of sight through a box of a view meets no slanted surface."""
        return (view.name, u, v) not in self._busy_columns

    @functools.cached_property
    def _busy_columns(self):
        """The slanted surfaces behind each box of each view that has any."""
        found = {}
        for box, surfaces in self.crossed.items():
            for v in VIEWS:
                here = found.setdefault((v.name, box[v.u], box[v.v]), {})
                here.update((id(s), s) for s in surfaces)
        return {column: list(here.values()) for column, here in found.items()}

    def surfaces(self, view, u, v):
        """The round and tilted faces that a line of sight through a box may meet."""
        return self._busy_columns.get((view.name, u, v), ())

    def key(self, point):
        """The cell that holds a point, or None outside the drawing."""
        box = []
        for axis in range(3):
            lines = self.grid[axis]
            i = bisect_right(lines, point[axis]) - 1
            if not 0 <= i < len(lines) - 1:
                return None
            box.append(i)
        box = tuple(box)
        rings = self.crossed.get(box)
        if rings is None:
            return box, WHOLE
        return box, (*(
            g.signature((box[g.view.u], box[g.view.v]), point[g.view.u], point[g.view.v])
            for g in self.views
        ), tuple(r.inside(point) for r in rings))

    def find(self, key):
        parent = self.parent
        if key not in parent:
            parent[key] = key
            return key
        root = key
        while parent[root] != root:
            root = parent[root]
        while parent[key] != root:
            parent[key], key = root, parent[key]
        return root

    def union(self, a, b):
        a, b = self.find(a), self.find(b)
        if a == b:
            return
        if a is None:
            a, b = b, a
        self.parent[a] = b

    def _fill(self):
        """Find the cells in every box and estimate their volumes."""
        # Uneven steps, so that no sample lies exactly on a line at 45 degrees.
        def spread(count):
            return [(np.arange(count) + shift) / count for shift in (0.437, 0.561, 0.519)]

        coarse, fine = spread(12), spread(36)
        self.busy = set()  # boxes where three or more surfaces may leave thin cells
        for box in itertools.product(*map(range, self.shape)):
            low = [self.grid[a][box[a]] for a in range(3)]
            width = [self.grid[a][box[a] + 1] - low[a] for a in range(3)]
            volume = width[0] * width[1] * width[2]
            rings = self.crossed.get(box)
            if rings is None:
                center = [w / 2 + v for v, w in zip(low, width)]
                key = self.key(center)
                self.volume[key] += volume
                self.sample.setdefault(key, center)
                continue
            curved = bool(rings)
            crowded = [
                g for g in self.views if g.crosses((box[g.view.u], box[g.view.v]))
            ]
            surfaces = len(rings) + sum(
                len(g.pieces[box[g.view.u], box[g.view.v]]) for g in crowded
            )
            steps = coarse
            if surfaces > 2 and len(rings) + len(crowded) > 1:
                self.busy.add(box)
                steps = fine
            ticks = [
                low[a] + width[a] * steps[a]
                if curved or any(a in (g.view.u, g.view.v) for g in crowded)
                else np.array([low[a] + width[a] / 2])
                for a in range(3)
            ]
            full = tuple(len(t) for t in ticks)
            masks = self._masks(box, ticks)
            code = _code(masks, full)
            _, where, counts = np.unique(code, return_index=True, return_counts=True)
            for spot, count in zip(where, counts):
                index = np.unravel_index(spot, full)
                point = [float(ticks[a][index[a]]) for a in range(3)]
                key = self.key(point)
                self.volume[key] += volume * float(count) / code.size
                self.sample.setdefault(key, point)
            if min(full) > 1:
                self._find_creases(masks, ticks, width)
            if crowded:
                self._add_thin_cells(box, low, width, crowded, coarse)
        for key in self.volume:
            if self.void[key[0]]:
                self.union(None, key)
            self.find(key)

    def _masks(self, box, ticks):
        """Per surface in a box: (view or None, which points are on one side, surface)."""
        full = tuple(len(t) for t in ticks)
        masks = []
        for g in self.views:
            u, v = g.view.u, g.view.v
            place = [1, 1, 1]
            place[u], place[v] = full[u], full[v]
            for piece in g.pieces.get((box[u], box[v]), ()):
                if piece.extruded:
                    # The first axis of a view always comes first in space as well.
                    table = piece.mask(ticks[u], ticks[v]).reshape(place)
                    masks.append((g, np.broadcast_to(table, full), piece))
        for r in self.crossed[box]:
            masks.append((None, r.mask(ticks), r))
        return masks

    def _find_creases(self, masks, ticks, width):
        """Note where two surfaces cross away from every grid line and drawn curve."""
        masks = [m for m in masks if m[1].any() and not m[1].all()]
        shape = [len(t) - 1 for t in ticks]

        def corners(array):
            return [
                array[i:i + shape[0], j:j + shape[1], k:k + shape[2]]
                for i, j, k in itertools.product((0, 1), repeat=3)
            ]

        for n, (view, one, first) in enumerate(masks):
            for m in range(n):
                other, two, second = masks[m]
                if view is not None and view is other:
                    continue
                pair = one * 2 + two.astype(int)
                if not np.bincount(pair.ravel(), minlength=4).all():
                    continue
                pair = corners(pair)
                meet = np.ones(shape, bool)
                for value in range(4):
                    meet &= np.any([c == value for c in pair], axis=0)
                for k, (_, third, _) in enumerate(masks):
                    if k not in (n, m) and meet.any():
                        around = corners(third)
                        meet &= np.all(around, axis=0) | ~np.any(around, axis=0)
                spots = np.argwhere(meet)
                if not len(spots):
                    continue
                for spot in spots[[0, len(spots) // 2, -1]]:
                    cells = {}
                    for step in itertools.product((0, 1), repeat=3):
                        at = tuple(spot + step)
                        point = [float(ticks[a][at[a]]) for a in range(3)]
                        cells[bool(one[at]), bool(two[at])] = self.key(point)
                    middle = [
                        float(ticks[a][spot[a]] + ticks[a][spot[a] + 1]) / 2 for a in range(3)
                    ]
                    place = _meeting_point((view, first), (other, second), middle, max(width))
                    if place is not None:
                        self.creases.append((place, cells))

    def _add_thin_cells(self, box, low, width, crowded, steps):
        """Record cells that are too thin for the regular samples to find."""
        spots, marks = [], [[low[a] + width[a] * s for s in steps[a]] for a in range(3)]
        for g in crowded:
            u, v = g.view.u, g.view.v
            reach = 1e-6 * min(width[u], width[v])
            points = [
                (low[u] + (reach if i else width[u] - reach),
                 low[v] + (reach if j else width[v] - reach))
                for i in (0, 1) for j in (0, 1)
            ]
            for piece in g.pieces[box[u], box[v]]:
                if not piece.extruded:
                    continue
                x, y = piece.mid
                points += [(x, y - reach), (x, y + reach), (x - reach, y), (x + reach, y)]
            for x, y in points:
                spots.append((g.view, x, y))
                marks[u].append(x)
                marks[v].append(y)
        for view, x, y in spots:
            for z in marks[view.depth] if len(crowded) > 1 else marks[view.depth][:1]:
                point = [0.0] * 3
                point[view.u], point[view.v], point[view.depth] = x, y, z
                key = self.key(point)
                if key is not None:
                    self.volume[key] += 0.0
                    self.sample.setdefault(key, point)

    def _merge(self):
        """Join cells across every grid plane where no face can be."""
        nudge = 1e-10 * self.size
        for axis in range(3):
            first, second = (a for a in range(3) if a != axis)
            seeing = [g for g in self.views if axis in (g.view.u, g.view.v)]
            for i, at in enumerate(self.grid[axis]):
                for j in range(len(self.grid[first]) - 1):
                    for k in range(len(self.grid[second]) - 1):
                        index = {axis: i, first: j, second: k}
                        drawn = True
                        for g in seeing:
                            side = 0 if g.view.u == axis else 1
                            other = g.view.v if side == 0 else g.view.u
                            drawn &= g.walls[side].get((i, index[other]), 0) > 0
                        if drawn:
                            continue
                        sides = []
                        for n in (i - 1, i):
                            box = tuple({**index, axis: n}[a] for a in range(3))
                            if not 0 <= n < self.shape[axis]:
                                sides.append(None)
                            elif box in self.crossed:
                                break
                            else:
                                sides.append((box, WHOLE))
                        if len(sides) == 2:
                            self.union(*sides)
                            continue
                        boxes = [tuple({**index, axis: n}[a] for a in range(3)) for n in (i - 1, i)]
                        spots = MANY if self.busy.intersection(boxes) else FEW
                        ticks, masks = [None] * 3, []
                        for a, n, spread in ((first, j, spots[0]), (second, k, spots[1])):
                            low, high = self.grid[a][n], self.grid[a][n + 1]
                            ticks[a] = low + (high - low) * np.array(spread)
                        for box, side in zip(boxes, (at - nudge, at + nudge)):
                            if box in self.crossed:
                                ticks[axis] = np.array([side])
                                masks += self._masks(box, ticks)
                        ticks[axis] = np.array([at])
                        full = tuple(len(t) for t in ticks)
                        for spot in np.unique(_code(masks, full), return_index=True)[1]:
                            where = np.unravel_index(spot, full)
                            point = [float(ticks[a][where[a]]) for a in range(3)]
                            point[axis] = at - nudge
                            before = self.key(point)
                            point[axis] = at + nudge
                            self.union(before, self.key(point))


def _code(masks, shape):
    """One number per point that tells apart the points on different sides."""
    code = np.zeros(shape, int)
    for _, mask, _ in masks:
        code = code * 2 + mask
        if code.max() > 2**40:
            code = np.unique(code, return_inverse=True)[1].reshape(shape)
    return code
