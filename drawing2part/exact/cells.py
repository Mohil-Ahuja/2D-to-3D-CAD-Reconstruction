"""Splits space into cells that a drawing says are either all solid or all empty.

Every face that is seen edge-on is drawn as a line, so a part whose faces are
all edge-on in some view can only change from solid to empty along the drawn
lines. Extruding those lines through space gives the cells.
"""

import itertools
import math
from bisect import bisect_right
from collections import defaultdict

from drawing2part.exact.drawing import VIEWS, Arc, Line


class Piece:
    """Part of a slanted line or arc that crosses one grid box from side to side."""

    __slots__ = ("curve", "lo", "hi", "rising", "upper", "right", "status", "mid")

    def __init__(self, curve, p, q, mid, status):
        if p[0] > q[0]:
            p, q = q, p
        self.curve, self.lo, self.hi, self.mid, self.status = curve, p, q, mid, status
        self.rising = q[1] > p[1]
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

    def above(self, u, v):
        if u <= self.lo[0]:
            return self.rising
        if u >= self.hi[0]:
            return not self.rising
        return v > self.at(0, u)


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


def _is_straight(curve, tol):
    return isinstance(curve, Line) and (
        abs(curve.p[0] - curve.q[0]) < tol or abs(curve.p[1] - curve.q[1]) < tol
    )


class ViewGrid:
    """One view cut up by the grid lines of its two axes."""

    def __init__(self, view, curves, grid, tol):
        self.view, self.tol = view, tol
        self.lines = (grid[view.u], grid[view.v])
        self.pieces = defaultdict(list)  # box -> pieces
        # walls[a][i, k]: what is drawn on grid line i of axis a, interval k.
        self.walls = (defaultdict(int), defaultdict(int))
        self.hits = (defaultdict(set), defaultdict(set))
        for curve in curves:
            if _is_straight(curve, tol):
                self._add_wall(curve)
            else:
                self._add_pieces(curve)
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

    def _add_pieces(self, curve):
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
            p, q = point(a), point(b)
            if math.dist(p, q) < 3 * self.tol:
                continue
            mid = point((a + b) / 2)
            box = self.interval(0, mid[0]), self.interval(1, mid[1])
            for known in self.pieces[box]:
                if math.dist(known.mid, mid) < 5 * self.tol:
                    known.status = max(known.status, curve.kind)
                    break
            else:
                self.pieces[box].append(Piece(curve, p, q, mid, curve.kind))

    def signature(self, box, u, v):
        """Which side of each piece in the box a point is on."""
        pieces = self.pieces.get(box)
        return tuple(p.above(u, v) for p in pieces) if pieces else ()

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
        points = defaultdict(list)
        for view in VIEWS:
            for c in drawing.curves(view):
                for p in (c.p, c.q) if isinstance(c, Line) else c.ends:
                    points[view.u].append(p[0])
                    points[view.v].append(p[1])
        self.size = max(max(v) - min(v) for v in points.values())
        self.tol = tol = 1e-7 * self.size
        for view in VIEWS:
            curves = drawing.curves(view)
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
                    if _is_straight(c, tol) and _is_straight(d, tol):
                        continue
                    for x, y in _crossings(c, d, tol):
                        points[view.u].append(x)
                        points[view.v].append(y)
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
        self.views = [ViewGrid(v, drawing.curves(v), self.grid, tol) for v in VIEWS]
        self.parent = {None: None}  # None stands for the empty space outside
        self.volume = defaultdict(float)
        self._fill()
        self._merge()

    def key(self, point):
        """The cell that holds a point, or None outside the drawing."""
        box = []
        for axis in range(3):
            lines = self.grid[axis]
            i = bisect_right(lines, point[axis]) - 1
            if not 0 <= i < len(lines) - 1:
                return None
            box.append(i)
        return tuple(box), tuple(
            g.signature((box[g.view.u], box[g.view.v]), point[g.view.u], point[g.view.v])
            for g in self.views
        )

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
        shape = [len(self.grid[a]) - 1 for a in range(3)]
        steps = [(i + 0.5) / 12 for i in range(12)]
        for box in itertools.product(*map(range, shape)):
            low = [self.grid[a][box[a]] for a in range(3)]
            width = [self.grid[a][box[a] + 1] - low[a] for a in range(3)]
            volume = width[0] * width[1] * width[2]
            crowded = [
                g for g in self.views if g.pieces.get((box[g.view.u], box[g.view.v]))
            ]
            if not crowded:
                self.volume[box, ((), (), ())] += volume
                continue
            ticks = [
                [low[a] + width[a] * s for s in steps]
                if any(a in (g.view.u, g.view.v) for g in crowded)
                else [low[a] + width[a] / 2]
                for a in range(3)
            ]
            signatures = []
            for g in self.views:
                u, v = g.view.u, g.view.v
                if g in crowded:
                    b = box[u], box[v]
                    signatures.append({
                        (i, j): g.signature(b, x, y)
                        for i, x in enumerate(ticks[u])
                        for j, y in enumerate(ticks[v])
                    })
                else:
                    signatures.append(defaultdict(tuple))
            count = len(ticks[0]) * len(ticks[1]) * len(ticks[2])
            for index in itertools.product(*(range(len(t)) for t in ticks)):
                key = box, tuple(
                    s[index[g.view.u], index[g.view.v]]
                    for g, s in zip(self.views, signatures)
                )
                self.volume[key] += volume / count
            self._add_thin_cells(box, low, width, crowded, steps)
        for key in self.volume:
            self.find(key)

    def _add_thin_cells(self, box, low, width, crowded, steps):
        """Record cells that are too thin for the regular samples to find."""
        spots, marks = [], [[low[a] + width[a] * s for s in steps] for a in range(3)]
        for g in crowded:
            u, v = g.view.u, g.view.v
            reach = 1e-6 * min(width[u], width[v])
            points = [
                (low[u] + (reach if i else width[u] - reach),
                 low[v] + (reach if j else width[v] - reach))
                for i in (0, 1) for j in (0, 1)
            ]
            for piece in g.pieces[box[u], box[v]]:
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
                        point = [0.0] * 3
                        for fj in (0.03, 0.27, 0.51, 0.76, 0.97):
                            for fk in (0.04, 0.23, 0.49, 0.77, 0.96):
                                for a, n, f in ((first, j, fj), (second, k, fk)):
                                    low, high = self.grid[a][n], self.grid[a][n + 1]
                                    point[a] = low + (high - low) * f
                                point[axis] = at - nudge
                                before = self.key(point)
                                point[axis] = at + nudge
                                self.union(before, self.key(point))
