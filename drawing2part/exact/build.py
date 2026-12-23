"""Turns solved cells into a short list of extrudes, revolves and cuts."""

import math
from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from drawing2part.exact.drawing import VIEWS, Arc

ADD, CUT, KEEP = "add", "cut", "keep"  # KEEP intersects with what is there
EVEN = 1e-8  # share of the volume that a list of steps may get wrong


@dataclass
class Prism:
    """A flat outline in one view, extruded between two depths."""

    mode: str
    view: object
    loops: list  # closed loops of ("line", p, q) and ("arc", p, mid, q, center)
    start: float
    end: float


@dataclass
class Turned:
    """A flat outline turned around an axis; its points are (radius, height)."""

    mode: str
    axis: int
    center: tuple  # in the two other axes
    loops: list


@dataclass
class Wedge:
    """The part of a box on one side of a tilted plane."""

    mode: str
    low: tuple
    high: tuple
    normal: tuple  # points into the wedge
    offset: float


@dataclass
class Block:
    """What several outlines have in common, such as a chamfer that turns a corner."""

    mode: str
    parts: list  # steps; the first adds, the others keep or cut


class PrismTable:
    """Sorts cells by the region they cover in one view and by their depth."""

    def __init__(self, planner, grid):
        self.planner, self.grid = planner, grid
        view, keys, atoms = grid.view, planner.keys, {}
        n = VIEWS.index(view)
        self.atom = np.array([
            atoms.setdefault(((k[0][view.u], k[0][view.v]), k[1][n]), len(atoms))
            for k in keys
        ])
        self.atoms = atoms
        self.layer = np.array([k[0][view.depth] for k in keys])
        self.count = len(planner.cells.grid[view.depth]) - 1

    def hull(self, target):
        """The shadow of the target, through the full depth."""
        shadow = np.zeros(len(self.atoms), bool)
        shadow[self.atom[target]] = True
        return shadow, 0, self.count

    def limits(self, group):
        """Steps that keep a group of cells but remove others, as (mode, choice)."""
        layers = self.layer[group]
        return [(KEEP, (self.hull(group)[0], int(layers.min()), int(layers.max()) + 1))]

    def best(self, allowed, missing, strict=True):
        """The most `missing` volume that one prism inside `allowed` can cover.

        If not `strict`, the prism may leave `allowed`, at the cost of that volume.
        """
        atoms, atom, layer, count = self.atoms, self.atom, self.layer, self.count
        full = np.ones((len(atoms), count), bool)
        gain = np.zeros((len(atoms), count))
        np.add.at(gain, (atom[missing], layer[missing]), self.planner.volume[missing])
        if strict:
            full[atom[~allowed], layer[~allowed]] = False
        else:
            np.add.at(gain, (atom[~allowed], layer[~allowed]), -self.planner.volume[~allowed])
        changes = [
            j for j in range(count + 1)
            if j in (0, count) or (full[:, j] != full[:, j - 1]).any()
            or (gain[:, j] > 0).any() != (gain[:, j - 1] > 0).any()
            or not strict
        ]
        bounds = np.array(changes)
        amount = np.add.reduceat(gain, bounds[:-1], axis=1)
        free = np.logical_and.reduceat(full, bounds[:-1], axis=1)
        useful = np.flatnonzero((amount > 0).any(axis=1))
        some, open_ = amount[useful], free[useful]
        best, found = 0.0, None
        for a in range(len(changes) - 1):
            covered = np.cumsum(some[:, a:], axis=1)
            if strict:
                covered = covered * np.logical_and.accumulate(open_[:, a:], axis=1)
            values = np.maximum(covered, 0).sum(axis=0)
            n = int(np.argmax(values > values.max() * (1 - 1e-9)))
            if values[n] > best * (1 + 1e-9):
                best, found = float(values[n]), (a, a + n + 1)
        if found is None:
            return 0.0, None
        a, b = found
        chosen = free[:, a:b].all(axis=1) if strict else amount[:, a:b].sum(axis=1) > 0
        return best, (chosen, changes[a], changes[b])

    def mask(self, choice):
        region, i, j = choice
        return region[self.atom] & (self.layer >= i) & (self.layer < j)

    def step(self, mode, choice):
        region, i, j = choice
        inside = {a for a, n in self.atoms.items() if region[n]}
        lines = self.planner.cells.grid[self.grid.view.depth]
        loops = outline(self.grid, inside)
        if mode == CUT:
            loops = [self._widen(loop) for loop in loops]
        return Prism(mode, self.grid.view, loops, lines[i], lines[j])

    def _widen(self, loop):
        """Let a cut around the whole part start outside it.

        Otherwise it only just touches the round sides of the part, which the kernel
        does not handle well.
        """
        (left, *_, right), (low, *_, high) = self.grid.lines
        corners = {(left, low), (right, low), (right, high), (left, high)}
        close = 1e-9 * (right - left + high - low)
        if len(loop) != 4 or any(
            s[0] != "line" or min(math.dist(s[1], c) for c in corners) > close for s in loop
        ):
            return loop
        extra = 10.0 ** math.ceil(math.log10(0.02 * max(right - left, high - low)))

        def move(p):
            return (
                p[0] + (extra if p[0] > (left + right) / 2 else -extra),
                p[1] + (extra if p[1] > (low + high) / 2 else -extra),
            )

        return [("line", move(p), move(q)) for _, p, q in loop]


class TurnedTable:
    """Sorts cells by the region they cover in a half plane that ends at an axis."""

    def __init__(self, planner, axis, center, circles):
        cells = planner.cells
        self.planner, self.axis, self.center = planner, axis, center
        self.lines = cells.grid[axis]
        self.walls = []  # per layer: (radius at the bottom, middle and top, curve)
        for n in range(len(self.lines) - 1):
            low, high = self.lines[n], self.lines[n + 1]
            walls = [(r, r, r, None) for r in circles]
            for ring in cells.rings.get((axis, n), ()):
                if ring.center == center:
                    p = ring.profile
                    walls.append((
                        max(0.0, p.radius(low)), p.radius((low + high) / 2),
                        max(0.0, p.radius(high)), p,
                    ))
            self.walls.append(sorted(walls, key=lambda w: w[1]))
        self.width = max(map(len, self.walls)) + 1
        first, second = (n for n in range(3) if n != axis)
        self.atom = np.zeros(len(planner.keys), int)
        for i, key in enumerate(planner.keys):
            point, n = cells.sample[key], key[0][axis]
            r = math.hypot(point[first] - center[0], point[second] - center[1])
            band = sum(
                (p.radius(point[axis]) if p else m) <= r for _, m, _, p in self.walls[n]
            )
            # Outside the last wall there is no outline to turn.
            self.atom[i] = n * self.width + (band if band < len(self.walls[n]) else -1)
        self.outside = np.array([
            n * self.width + self.width - 1 for n in range(len(self.walls))
        ])

    def hull(self, target):
        region = np.zeros(len(self.walls) * self.width, bool)
        region[self.atom[target & (self.planner.volume > 0)]] = True
        region[self.outside] = False
        return region

    def limits(self, group):
        group = group & (self.planner.volume > 0)
        used = np.zeros(len(self.walls) * self.width, bool)
        used[self.atom[group]] = True
        layers = np.unique(np.flatnonzero(used) // self.width)
        if not len(layers):
            return []
        if not used[self.outside].any():
            return [(KEEP, used)]
        around = np.zeros(len(used), bool)
        for n in layers:
            around[n * self.width:n * self.width + len(self.walls[n])] = True
        around &= ~used
        return [(CUT, around)] if around.any() else []

    def best(self, allowed, missing):
        volume = self.planner.volume
        region = np.ones(len(self.walls) * self.width, bool)
        region[self.atom[~allowed & (volume > 1e-9 * self.planner.total)]] = False
        region[self.outside] = False
        gain = np.zeros(len(region))
        np.add.at(gain, self.atom[missing], volume[missing])
        region &= gain > 1e-9 * self.planner.total
        value = gain[region].sum()
        return (value, region) if value > 0 else (0.0, None)

    def mask(self, choice):
        return choice[self.atom]

    def step(self, mode, choice):
        chosen = choice.reshape(len(self.walls), self.width)
        lines, segments = self.lines, []
        for n, walls in enumerate(self.walls):
            low, high = lines[n], lines[n + 1]
            if chosen[n, 0]:
                segments.append(((0.0, high), (0.0, (low + high) / 2), (0.0, low), None))
            for j, (a, m, b, profile) in enumerate(walls):
                if chosen[n, j] == chosen[n, j + 1]:
                    continue
                p, q = (a, low), (b, high)
                if not chosen[n, j]:
                    p, q = q, p
                curve = profile.curve if profile else None
                segments.append((p, (m, (low + high) / 2), q, curve))
        for n, t in enumerate(lines):
            above = [0.0] + [w[0] for w in self.walls[n]] if n < len(self.walls) else [0.0]
            below = [0.0] + [w[2] for w in self.walls[n - 1]] if n else [0.0]
            stops = sorted(above + below)
            for a, b in zip(stops, stops[1:]):
                if b - a < 1e-6 * stops[-1]:
                    continue
                m = (a + b) / 2
                up = n < len(self.walls) and chosen[n, sum(r < m for r in above) - 1]
                down = n > 0 and chosen[n - 1, sum(r < m for r in below) - 1]
                if up and not down:
                    segments.append(((a, t), (m, t), (b, t), None))
                elif down and not up:
                    segments.append(((b, t), (m, t), (a, t), None))
        size = max(lines[-1] - lines[0], *(w[1] for walls in self.walls for w in walls))
        return Turned(mode, self.axis, self.center, chain(segments, size))


class WedgeTable:
    """The two sides of a tilted face, within the box around the face."""

    def __init__(self, planner, slope):
        self.planner, self.slope = planner, slope
        cells, near = planner.cells, []
        for key in planner.keys:
            point = [
                (cells.grid[a][n] + cells.grid[a][n + 1]) / 2 for a, n in enumerate(key[0])
            ]
            near.append(all(a < p < b for a, p, b in zip(slope.low, point, slope.high)))
        inside = np.array([slope.inside(cells.sample[k]) for k in planner.keys])
        self.near = np.array(near)
        self.sides = self.near & inside, self.near & ~inside

    def limits(self, group):
        for n, side in enumerate(self.sides):
            if not (group & ~side).any():
                return [(KEEP, n)]
        return []

    def best(self, allowed, missing):
        volume = self.planner.volume
        best = (0.0, None)
        for n, side in enumerate(self.sides):
            if volume[side & ~allowed].sum() < 1e-9 * self.planner.total:
                value = volume[side & missing].sum()
                if value > best[0]:
                    best = value, n
        return best

    def mask(self, choice):
        return self.sides[choice]

    def step(self, mode, choice):
        s, sign = self.slope, 1 if choice else -1
        normal = tuple(sign * n for n in s.normal)
        return Wedge(mode, s.low, s.high, normal, sign * s.offset)


class Planner:
    """Finds a short list of steps that fills exactly the solid cells."""

    def __init__(self, cells, solution):
        self.cells = cells
        self.keys = keys = list(cells.volume)
        self.volume = np.array([cells.volume[k] for k in keys])
        self.target = np.array([solution[cells.find(k)] for k in keys])
        self.total = self.volume[self.target].sum()
        self.prisms = [PrismTable(self, grid) for grid in cells.views]
        self.turned = [
            TurnedTable(self, axis, center, circles)
            for (axis, center), circles in cells.circles.items()
        ]
        self.tables = self.prisms + self.turned + [WedgeTable(self, s) for s in cells.slopes]

    def _best(self, allowed, missing):
        """The step inside `allowed` that covers the most `missing` volume."""
        best = (0.0, None)
        for table in self.tables:
            value, choice = table.best(allowed, missing)
            if value > best[0] * (1 + 1e-9):
                best = value, (table, choice)
        return best[1]

    def _overshoot(self, have, wrong, missing, mode, small):
        """The step that brings the shape closest to the target on balance."""
        fair = ~have | wrong if mode == CUT else have | missing
        best = (small, None)
        for table in self.prisms:
            value, choice = table.best(fair, wrong if mode == CUT else missing, False)
            if value > best[0]:
                best = value, (table, choice)
        return best[1]

    def _groups(self, wanted):
        """Cells that hang together, the largest groups first, then box by box."""
        boxes = defaultdict(list)
        for i in np.flatnonzero(wanted & (self.volume > 0)):
            boxes[self.keys[i][0]].append(i)
        groups, left = [], set(boxes)
        while left:
            todo, group = [left.pop()], []
            while todo:
                box = todo.pop()
                group.append(box)
                for axis in range(3):
                    for step in (-1, 1):
                        near = (*box[:axis], box[axis] + step, *box[axis + 1:])
                        if near in left:
                            left.remove(near)
                            todo.append(near)
            groups.append(group)
        groups += [[box] for group in groups if len(group) > 1 for box in group]
        masks = []
        for group in groups:
            mask = np.zeros(len(self.keys), bool)
            mask[[i for box in group for i in boxes[box]]] = True
            masks.append((self.volume[mask].sum(), mask))
        masks.sort(key=lambda m: -m[0])
        return masks

    def _block(self, allowed, wanted, small, most=4, tries=12):
        """Outlines whose common part covers a group of cells and nothing else."""
        for value, group in self._groups(wanted)[:tries]:
            if value <= small:
                break
            limits = [
                (table, mode, choice, table.mask(choice) == (mode == KEEP))
                for table in self.tables for mode, choice in table.limits(group)
            ]
            best = None
            for table, mode, choice, mask in limits:
                if mode != KEEP or isinstance(table, WedgeTable):
                    continue
                parts, have = [(ADD, (table, choice))], mask
                while (over := self.volume[have & ~allowed].sum()) > 0 and len(parts) < most:
                    table, mode, choice, mask = min(
                        limits, key=lambda x: self.volume[have & x[3] & ~allowed].sum()
                    )
                    if self.volume[have & mask & ~allowed].sum() >= over:
                        break
                    parts.append((mode, (table, choice)))
                    have = have & mask
                if over < 1e-9 * self.total and (best is None or len(parts) < len(best)):
                    best = parts
            if best:
                return best
        return None

    def _mask(self, choice):
        if isinstance(choice, list):  # a block
            mask = self._mask(choice[0][1])
            for mode, part in choice[1:]:
                mask = mask & (self._mask(part) == (mode == KEEP))
            return mask
        table, choice = choice
        return table.mask(choice)

    def _step(self, mode, choice):
        if isinstance(choice, list):
            return Block(mode, [self._step(*part) for part in choice])
        table, choice = choice
        return table.step(mode, choice)

    def _run(self, first, most=60, blocks=False):
        """Start from the `first` prisms, then add and cut until the cells match."""
        steps, have = [], np.zeros(len(self.target), bool)
        for mode, choice in first:
            mask = self._mask(choice)
            have = have & mask if mode == KEEP else have | mask
            steps.append((mode, choice))
        small = 2e-9 * self.total
        while len(steps) < most:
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
                if choice is None and blocks:
                    choice, mode = self._block(self.target, missing, small), ADD
                    if choice is None:
                        choice, mode = self._block(~self.target, wrong, small), CUT
                if choice is None:
                    mode = CUT if over > small else ADD
                    # No single step fits, as where two chamfers meet in an inner
                    # corner: cut or add a little too much and repair it later.
                    choice = self._overshoot(have, wrong, missing, mode, small)
                if choice is None:
                    break
            mask = self._mask(choice)
            have = have & ~mask if mode == CUT else have | mask
            steps.append((mode, choice))
        left = self.volume[have != self.target].sum() / self.total
        return left, len(steps), steps

    def _oddness(self, steps):
        """Low if the steps start with a large outline, as a person would."""
        (_, first), *rest = steps or [(ADD, None)]
        if first is None or isinstance(first, list) or not isinstance(first[0], PrismTable):
            return 2.0
        mask = self._mask(first)
        if rest and rest[0][0] == KEEP:
            mask = mask & self._mask(rest[0][1])
        return 1 - self.volume[mask & self.target].sum() / self.total

    def plans(self):
        """Different lists of steps for the same cells, the shortest first."""
        hulls = [(t, t.hull(self.target)) for t in self.prisms]
        starts = [[]]
        starts += [[(ADD, h)] for h in hulls]
        starts += [[(ADD, a), (KEEP, b)] for a in hulls for b in hulls if a is not b]
        starts.append([(ADD, hulls[0]), (KEEP, hulls[1]), (KEEP, hulls[2])])
        around = [(t, t.hull(self.target)) for t in self.turned]
        around = [(self.volume[self._mask(a)].sum(), n, a) for n, a in enumerate(around)]
        around = [a for size, _, a in sorted(around, reverse=True)[:4] if size > 0]
        starts += [[(ADD, a)] for a in around]
        starts += [[(ADD, h), (KEEP, a)] for a in around for h in hulls]
        runs, most = [], 60
        for blocks in (False, True):
            if blocks and most <= 12:
                break
            for first in starts:
                runs.append(self._run(first, most, blocks))
                if runs[-1][0] < EVEN:
                    most = min(most, runs[-1][1])
        exact = sorted((r for r in runs if r[0] < EVEN), key=lambda r: (r[1], self._oddness(r[2])))
        if not exact:
            exact = [min(runs, key=lambda r: r[:2])]
        done = []
        for n, first in enumerate([None] * len(exact) + starts):
            left, _, steps = exact[n] if first is None else self._run(first)
            if not steps or left >= EVEN and n or repr(steps) in done:
                continue
            done.append(repr(steps))
            yield [self._step(mode, choice) for mode, choice in steps]


def outline(grid, inside):
    """Closed loops around a set of regions, with the material on the left."""
    size = max(line[-1] - line[0] for line in grid.lines)
    reach = 1e-9 * size
    segments = []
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
        segments.append((p, m, q, piece.curve if piece else None))
    return chain(segments, size)


def chain(pieces, size):
    """Join (start, middle, end, curve) segments, material on the left, to loops."""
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

    for p, m, q, curve in pieces:
        p, q = corner(p), corner(q)
        if p != q:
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
        loop, n = [], first
        while n not in used:
            used.add(n)
            loop.append(segments[n])
            options = [o for o in starts[segments[n][2]] if o not in used]
            if not options:
                break
            arrive = heading(segments[n], True)
            # Turn left as sharply as possible, so shapes that only touch stay apart.
            n = max(
                options,
                key=lambda o: (heading(segments[o], False) - arrive + math.pi) % (2 * math.pi),
            )
        loops += map(_simplify, _split(loop))
    return [s for s in loops if s]


def _split(loop):
    """Cut a loop that touches itself into loops that do not."""
    out, path, place = [], [], {}
    for segment in loop:
        place[segment[0]] = len(path)
        path.append(segment)
        if segment[2] in place:
            start = place[segment[2]]
            out.append(path[start:])
            for closed in path[start:]:
                place.pop(closed[0], None)
            path = path[:start]
    return out + [path] if path else out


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
        if not isinstance(curve, Arc):
            return []  # a sliver without an inside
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
            out.append(("arc", p, curve.point(begin + sweep / 2), q, curve.center))
        else:
            out.append(("line", p, q))
    return out


def _area(loop):
    if loop[0][0] == "circle":
        return math.pi * loop[0][2] ** 2
    points = _corners(loop)
    return sum(a[0] * b[1] - b[0] * a[1] for a, b in zip(points, points[1:] + points[:1])) / 2


def _contains(loop, p):
    """True if a point is inside a loop, by counting crossings to its right."""
    if loop[0][0] == "circle":
        return math.dist(loop[0][1], p) < loop[0][2]
    points = _corners(loop)
    inside = False
    for a, b in zip(points, points[1:] + points[:1]):
        if (a[1] > p[1]) != (b[1] > p[1]):
            inside ^= p[0] < a[0] + (b[0] - a[0]) * (p[1] - a[1]) / (b[1] - a[1])
    return inside


def _corners(loop):
    """A loop of lines and arcs as a polygon."""
    points = []
    for kind, *data in loop:
        points.append(data[0])
        if kind == "arc":
            points += _arc_points(*data[:3])
    return points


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


def to_script(steps):
    """Write the steps as an editable build123d script."""

    def pair(p):
        return f"({_number(p[0])}, {_number(p[1])})"

    def curve(kind, *data):
        if kind == "line":
            return f"Line({', '.join(map(pair, data))})"
        p, m, q, (x, y) = data
        radius = math.dist(m, (x, y))
        if max(abs(math.dist(e, (x, y)) - radius) for e in (p, q)) > 1e-8 * radius:
            return f"ThreePointArc({', '.join(map(pair, data[:3]))})"
        # The kernel copes best with arcs that share an exact centre with other faces.
        a, b, c = (math.degrees(math.atan2(e[1] - y, e[0] - x)) for e in (p, m, q))
        sweep = (c - a) % 360
        if (b - a) % 360 > sweep:
            sweep -= 360
        return f"CenterArc({pair((x, y))}, {_number(radius)}, {_number(a)}, {_number(sweep)})"

    def shape(loop):
        kind, *data = loop[0]
        if kind == "circle":
            return f"Pos{pair(data[0])} * Circle({_number(data[1])})"
        return f"make_face([{', '.join(curve(*s) for s in loop)}])"

    def title(step):
        if isinstance(step, Block):
            return "where outlines overlap"
        if isinstance(step, Wedge):
            return "a corner behind a tilted plane"
        if isinstance(step, Turned):
            return f"turned around the {'XYZ'[step.axis]} axis"
        return f"outline from the {step.view.name} view"

    def write(step, name, first):
        """Lines that add a step to the solid called `name`, or start it."""
        sign = {ADD: "+", CUT: "-", KEEP: "&"}[step.mode]
        start = f"{name} = " if first else f"{name} = {name} {sign} "
        if isinstance(step, Block):
            lines = []
            for n, part in enumerate(step.parts):
                lines += write(part, "block", n == 0)
            return [*lines, f"{start}block"]
        if isinstance(step, Wedge):
            middle = [(a + b) / 2 for a, b in zip(step.low, step.high)]
            above = sum(a * b for a, b in zip(step.normal, middle)) - step.offset
            origin = [m - above * a for m, a in zip(middle, step.normal)]
            place, spot, tilt, size = (
                ", ".join(map(_number, values)) for values in
                (origin, middle, step.normal, [b - a for a, b in zip(step.low, step.high)])
            )
            return [
                f"plane = Plane(({place}), z_dir=({tilt}))",
                f"corner = split(Pos({spot}) * Box({size}), plane, keep=Keep.TOP)",
                f"{start}corner",
            ]
        x, z, origin = [0, 0, 0], [0, 0, 0], [0, 0, 0]
        if isinstance(step, Turned):
            one, two = (a for a in range(3) if a != step.axis)
            origin[one], origin[two] = step.center
            # The height of the outline runs along the axis.
            x[one], z[two] = 1, -1 if step.axis == 2 or one == 1 else 1
            make = "revolve(plane * sketch, Axis(plane.origin, plane.y_dir))"
        else:
            view = step.view
            x[view.u] = 1
            # The front view looks along +y, so its sketch faces the other way.
            flip = view.name == "front"
            z[view.depth] = -1 if flip else 1
            origin[view.depth] = step.end if flip else step.start
            make = f"extrude(plane * sketch, {_number(step.end - step.start)})"
        place = ", ".join(_number(o) for o in origin)
        faces = [" - ".join(map(shape, [outer, *holes])) for outer, holes in _nest(step.loops)]
        return [
            f"plane = Plane(({place}), x_dir={tuple(x)}, z_dir={tuple(z)})",
            f"sketch = {faces[0]}",
            *(f"sketch += {f}" for f in faces[1:]),
            f"{start}{make}",
        ]

    out = ["from build123d import *", ""]
    for n, step in enumerate(steps):
        out += [f"# Step {n + 1}: {step.mode}, {title(step)}", *write(step, "part", n == 0), ""]
    return "\n".join(out)


def to_solid(steps):
    """Build the solid by running the script, so that both always agree."""
    scope = {}
    exec(to_script(steps), scope)
    return scope["part"]
