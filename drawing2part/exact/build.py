"""Turns solved cells into a short list of extrudes and cuts, and builds the solid."""

import math
from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from drawing2part.exact.drawing import VIEWS, Arc

ADD, CUT, KEEP = "add", "cut", "keep"  # KEEP intersects with what is there


@dataclass
class Prism:
    """A flat outline in one view, extruded between two depths."""

    mode: str
    view: object
    loops: list  # closed loops of ("line", p, q) and ("arc", p, mid, q) segments
    start: float
    end: float


class Planner:
    """Finds a short list of prisms that fills exactly the solid cells."""

    def __init__(self, cells, solution):
        self.cells = cells
        keys = list(cells.volume)
        self.volume = np.array([cells.volume[k] for k in keys])
        self.target = np.array([solution[cells.find(k)] for k in keys])
        self.total = self.volume[self.target].sum()
        self.tables = []
        for grid in cells.views:
            view, atoms = grid.view, {}
            n = VIEWS.index(view)
            atom = np.array([
                atoms.setdefault(((k[0][view.u], k[0][view.v]), k[1][n]), len(atoms))
                for k in keys
            ])
            layer = np.array([k[0][view.depth] for k in keys])
            count = len(cells.grid[view.depth]) - 1
            self.tables.append((grid, atoms, atom, layer, count))

    def _columns(self, table, wanted):
        """Per outline region and layer: True if all of its cells are wanted."""
        _, atoms, atom, layer, count = table
        full = np.ones((len(atoms), count), bool)
        full[atom[~wanted], layer[~wanted]] = False
        return full

    def _best(self, allowed, missing):
        """The prism inside `allowed` that covers the most `missing` volume."""
        best = (0.0, None)
        for table in self.tables:
            _, atoms, atom, layer, count = table
            full = self._columns(table, allowed)
            gain = np.zeros((len(atoms), count))
            np.add.at(gain, (atom[missing], layer[missing]), self.volume[missing])
            changes = [
                j for j in range(count + 1)
                if j in (0, count) or (full[:, j] != full[:, j - 1]).any()
                or (gain[:, j] > 0).any() != (gain[:, j - 1] > 0).any()
            ]
            for a, i in enumerate(changes):
                region = np.ones(len(atoms), bool)
                covered = np.zeros(len(atoms))
                for low, high in zip(changes[a:], changes[a + 1:]):
                    region &= full[:, low:high].all(axis=1)
                    covered += gain[:, low:high].sum(axis=1)
                    value = covered[region].sum()
                    if value > best[0] * (1 + 1e-9):
                        best = (value, (table, region.copy(), i, high))
        return best[1]

    def _mask(self, choice):
        (_, _, atom, layer, _), region, i, j = choice
        return region[atom] & (layer >= i) & (layer < j)

    def _run(self, first):
        """Start from the `first` prisms, then add and cut until the cells match."""
        steps, have = [], np.zeros(len(self.target), bool)
        for mode, choice in first:
            mask = self._mask(choice)
            have = have & mask if mode == KEEP else have | mask
            steps.append((mode, choice))
        small = 1e-7 * self.total
        while len(steps) < 60:
            wrong = have & ~self.target
            missing = self.target & ~have
            over, under = self.volume[wrong].sum(), self.volume[missing].sum()
            if over <= small and under <= small:
                break
            # Cutting first is only safe where nothing that is wanted is removed.
            mode = CUT if over > small else ADD
            allowed = ~self.target if mode == CUT else self.target
            choice = self._best(allowed, wrong if mode == CUT else missing)
            if choice is None:
                if mode == CUT and under > small:
                    choice, mode = self._best(self.target, missing), ADD
                if choice is None:
                    break
            mask = self._mask(choice)
            have = have & ~mask if mode == CUT else have | mask
            steps.append((mode, choice))
        left = self.volume[have != self.target].sum() / self.total
        return left, len(steps), steps

    def plan(self):
        hulls = []
        for table in self.tables:
            _, atoms, atom, layer, count = table
            shadow = np.zeros(len(atoms), bool)
            shadow[atom[self.target]] = True
            hulls.append((table, shadow, 0, count))
        starts = [[]]
        starts += [[(ADD, h)] for h in hulls]
        starts += [[(ADD, a), (KEEP, b)] for a in hulls for b in hulls if a is not b]
        starts.append([(ADD, hulls[0]), (KEEP, hulls[1]), (KEEP, hulls[2])])
        runs = [self._run(first) for first in starts]
        exact = [r for r in runs if r[0] < 1e-6]
        self.left, _, steps = min(exact or runs, key=lambda r: (r[1], r[0]) if exact else r[:2])
        prisms = []
        for mode, choice in steps:
            (grid, atoms, _, _, _), region, i, j = choice
            inside = {a for a, n in atoms.items() if region[n]}
            lines = self.cells.grid[grid.view.depth]
            prisms.append(Prism(mode, grid.view, outline(grid, inside), lines[i], lines[j]))
        return prisms


def outline(grid, inside):
    """Closed loops around a set of regions, with the material on the left."""
    size = max(line[-1] - line[0] for line in grid.lines)
    reach = 1e-9 * size
    names, starts, segments = {}, defaultdict(list), []

    def corner(p):
        # Neighbouring ends agree to rounding error, so look one step around.
        a, b = round(p[0] / (1e-6 * size)), round(p[1] / (1e-6 * size))
        for i in (0, -1, 1):
            for j in (0, -1, 1):
                if (a + i, b + j) in names:
                    return names[a + i, b + j]
        names[a, b] = p
        return p

    for points, normal, _, (p, q), piece in grid.fragments():
        m = points[len(points) // 2]
        before, after = (
            grid.region(m[0] + s * reach * normal[0], m[1] + s * reach * normal[1]) in inside
            for s in (-1, 1)
        )
        if before == after:
            continue
        # `after` is on the side of the normal; keep the material on the left.
        left = (-(q[1] - p[1]), q[0] - p[0])
        ahead = left[0] * normal[0] + left[1] * normal[1] > 0
        if ahead != after:
            p, q = q, p
        curve = piece.curve if piece else None
        p, q = corner(p), corner(q)
        if p == q:
            continue
        starts[p].append(len(segments))
        segments.append((p, m, q, curve))

    def heading(segment, at_end):
        p, m, q, curve = segment
        if isinstance(curve, Arc):
            t = q if at_end else p
            x, y = t[0] - curve.center[0], t[1] - curve.center[1]
            turn = (m[0] - p[0]) * (q[1] - p[1]) - (m[1] - p[1]) * (q[0] - p[0])
            return math.atan2(x, -y) if turn > 0 else math.atan2(-x, y)
        return math.atan2(q[1] - p[1], q[0] - p[0])

    loops, used = [], set()
    for first in range(len(segments)):
        if first in used:
            continue
        chain, n = [], first
        while n not in used:
            used.add(n)
            chain.append(segments[n])
            options = [o for o in starts[segments[n][2]] if o not in used]
            if not options:
                break
            arrive = heading(segments[n], True)
            # Turn left as sharply as possible, so shapes that only touch stay apart.
            n = max(
                options,
                key=lambda o: (heading(segments[o], False) - arrive + math.pi) % (2 * math.pi),
            )
        loops.append(_simplify(chain))
    return loops


def _simplify(chain):
    """Join neighbouring segments that lie on the same line or circle."""

    def same(a, b):
        c, d = a[3], b[3]
        if isinstance(c, Arc) != isinstance(d, Arc):
            return False
        if isinstance(c, Arc):
            return math.dist(c.center, d.center) + abs(c.radius - d.radius) < 1e-5 * c.radius
        ax, ay = a[2][0] - a[0][0], a[2][1] - a[0][1]
        bx, by = b[2][0] - b[0][0], b[2][1] - b[0][1]
        size = math.hypot(ax, ay) * math.hypot(bx, by)
        return abs(ax * by - ay * bx) < 1e-6 * size and ax * bx + ay * by > 0

    for shift in range(len(chain)):
        if not same(chain[shift - 1], chain[shift]):
            chain = chain[shift:] + chain[:shift]
            break
    else:
        curve = chain[0][3]
        return [("circle", curve.center, curve.radius)]
    groups = [[chain[0]]]
    for segment in chain[1:]:
        if same(groups[-1][-1], segment):
            groups[-1].append(segment)
        else:
            groups.append([segment])
    out = []
    for group in groups:
        p, q, curve = group[0][0], group[-1][2], group[0][3]
        if isinstance(curve, Arc):
            m = group[0][1]
            cx, cy = curve.center
            begin = math.atan2(p[1] - cy, p[0] - cx)
            sweep = (math.atan2(q[1] - cy, q[0] - cx) - begin) % (2 * math.pi)
            early = (math.atan2(m[1] - cy, m[0] - cx) - begin) % (2 * math.pi)
            if early > math.pi:  # the arc runs clockwise
                sweep -= 2 * math.pi
            out.append(("arc", p, curve.point(begin + sweep / 2), q))
        else:
            out.append(("line", p, q))
    return out


def _area(loop):
    if loop[0][0] == "circle":
        return math.pi * loop[0][2] ** 2
    points = [p for s in loop for p in s[1:-1]]
    return sum(a[0] * b[1] - b[0] * a[1] for a, b in zip(points, points[1:] + points[:1])) / 2


def _contains(loop, p):
    """True if a point is inside a loop, by counting crossings to its right."""
    if loop[0][0] == "circle":
        return math.dist(loop[0][1], p) < loop[0][2]
    points = []
    for kind, *data in loop:
        points.append(data[0])
        if kind == "arc":
            points += _arc_points(*data)
    inside = False
    for a, b in zip(points, points[1:] + points[:1]):
        if (a[1] > p[1]) != (b[1] > p[1]):
            inside ^= p[0] < a[0] + (b[0] - a[0]) * (p[1] - a[1]) / (b[1] - a[1])
    return inside


def _arc_points(p, m, q, count=16):
    ax, ay, bx, by = m[0] - p[0], m[1] - p[1], q[0] - p[0], q[1] - p[1]
    d = 2 * (ax * by - ay * bx)
    x = (by * (ax**2 + ay**2) - ay * (bx**2 + by**2)) / d
    y = (ax * (bx**2 + by**2) - bx * (ax**2 + ay**2)) / d
    r, start = math.hypot(x, y), math.atan2(-y, -x)
    sweep = (math.atan2(by - y, bx - x) - start) % (2 * math.pi)
    if d < 0:
        sweep -= 2 * math.pi
    return [
        (p[0] + x + r * math.cos(start + sweep * i / count),
         p[1] + y + r * math.sin(start + sweep * i / count))
        for i in range(1, count)
    ]


def _nest(loops):
    """Pair every outer loop with the holes directly inside it."""
    order = sorted(loops, key=lambda loop: -abs(_area(loop)))
    outers = []
    for n, loop in enumerate(order):
        kind, *data = loop[0]
        if kind == "circle":
            probe = data[0]
        elif kind == "arc":
            probe = data[1]
        else:
            probe = tuple((a + b) / 2 for a, b in zip(*data))
        around = [m for m in range(n) if _contains(order[m], probe)]
        if len(around) % 2 == 0:
            outers.append((n, loop, []))
        else:
            parent = next(o for o in reversed(outers) if o[0] in around)
            parent[2].append(loop)
    return [(loop, holes) for _, loop, holes in outers]


def _number(value):
    value = round(value, 10)
    return repr(int(value) if value == int(value) else value)


def to_script(prisms):
    """Write the steps as an editable build123d script."""

    def pair(p):
        return f"({_number(p[0])}, {_number(p[1])})"

    def shape(loop):
        kind, *data = loop[0]
        if kind == "circle":
            return f"Pos{pair(data[0])} * Circle({_number(data[1])})"
        names = {"line": "Line", "arc": "ThreePointArc"}
        parts = ", ".join(f"{names[k]}({', '.join(map(pair, d))})" for k, *d in loop)
        return f"make_face([{parts}])"

    out = ["from build123d import *", ""]
    for n, prism in enumerate(prisms):
        view = prism.view
        x, z, origin = [0, 0, 0], [0, 0, 0], [0, 0, 0]
        x[view.u] = 1
        # The front view looks along +y, so its sketch faces the other way.
        flip = view.name == "front"
        z[view.depth] = -1 if flip else 1
        origin[view.depth] = prism.end if flip else prism.start
        place = ", ".join(_number(o) for o in origin)
        out.append(f"# Step {n + 1}: {prism.mode}, outline from the {view.name} view")
        out.append(f"plane = Plane(({place}), x_dir={tuple(x)}, z_dir={tuple(z)})")
        faces = []
        for outer, holes in _nest(prism.loops):
            faces.append(" - ".join([shape(outer), *map(shape, holes)]))
        out.append(f"sketch = {faces[0]}")
        out += [f"sketch += {f}" for f in faces[1:]]
        solid = f"extrude(plane * sketch, {_number(prism.end - prism.start)})"
        sign = {ADD: "+", CUT: "-", KEEP: "&"}[prism.mode]
        out += [f"part = {solid}" if n == 0 else f"part = part {sign} {solid}", ""]
    return "\n".join(out)


def to_solid(prisms):
    """Build the solid by running the script, so that both always agree."""
    scope = {}
    exec(to_script(prisms), scope)
    return scope["part"]
