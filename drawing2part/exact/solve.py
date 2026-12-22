"""Finds which cells are solid so that the part gives exactly the drawing."""

import itertools
import math

from ortools.sat.python import cp_model

from drawing2part.exact.cells import WHOLE, Cells
from drawing2part.exact.check import distance
from drawing2part.exact.drawing import VIEWS, VISIBLE, Freeform

SAME_ANGLE = 0.02  # radians


class Logic:
    """Boolean formulas over integer literals, with True and False folded away."""

    def __init__(self):
        self.model = cp_model.CpModel()
        self.vars = [None]
        self.cache = {}

    def new(self):
        self.vars.append(self.model.new_bool_var(""))
        return len(self.vars) - 1

    @staticmethod
    def neg(a):
        return (not a) if isinstance(a, bool) else -a

    def literal(self, a):
        return self.vars[a] if a > 0 else self.vars[-a].negated()

    def clause(self, *items):
        if any(i is True for i in items):
            return
        self.model.add_bool_or([self.literal(i) for i in items if i is not False])

    def any(self, items):
        items = {i for i in items if i is not False}
        if any(i is True for i in items) or any(-i in items for i in items):
            return True
        if not items:
            return False
        if len(items) == 1:
            return items.pop()
        key = "or", frozenset(items)
        if key not in self.cache:
            out = self.cache[key] = self.new()
            self.clause(-out, *items)
            for i in items:
                self.clause(out, -i)
        return self.cache[key]

    def all(self, items):
        return self.neg(self.any([self.neg(i) for i in items]))

    def xor(self, a, b):
        if isinstance(a, bool):
            a, b = b, a
        if isinstance(a, bool):
            return a != b
        if isinstance(b, bool):
            return -a if b else a
        if a == b:
            return False
        if a == -b:
            return True
        flip = (a < 0) != (b < 0)
        key = "xor", *sorted((abs(a), abs(b)))
        if key not in self.cache:
            out = self.cache[key] = self.new()
            _, a, b = key
            self.clause(-out, a, b)
            self.clause(-out, -a, -b)
            self.clause(out, -a, b)
            self.clause(out, a, -b)
        return -self.cache[key] if flip else self.cache[key]


class Solver:
    def __init__(self, drawing, max_solutions=8, time_limit=60):
        self.cells = Cells(drawing)
        self.logic = Logic()
        self.max_solutions, self.time_limit = max_solutions, time_limit
        self.complete = False
        self.occupied = {None: False}
        for key in self.cells.volume:
            root = self.cells.find(key)
            if root not in self.occupied:
                self.occupied[root] = self.logic.new()
        self.columns = {}  # lines of sight that meet no slanted surface
        self.seen = {}  # rule -> [literal that is true if it holds, view, ends, status]
        self.conflicts = []  # drawn or missing lines that the best answer can't explain
        for grid in self.cells.views:
            for points, normal, status, ends, _ in grid.fragments():
                # Where nothing slanted is behind it, all of a fragment looks the same.
                for point in points[1:2] if self._is_plain(grid, points, normal) else points:
                    self._constrain(grid, point, normal, status, ends)
        for crease in self.cells.creases:
            self._forbid_crease(drawing, *crease)

    def _sides(self, grid, point, normal):
        reach = 1e-9 * self.cells.size
        return [tuple(p + s * reach * n for p, n in zip(point, normal)) for s in (-1, 1)]

    def _is_plain(self, grid, points, normal):
        return all(
            self.cells.plain(grid.view, grid.interval(0, u), grid.interval(1, v))
            for u, v in self._sides(grid, points[len(points) // 2], normal)
        )

    def _forbid_crease(self, drawing, point, cells):
        """Two surfaces may only meet in an edge where every view shows a line."""
        for view in VIEWS:
            at = point[view.u], point[view.v]
            # Other curves than lines and arcs are only known approximately.
            if all(
                distance(at, c) > (1e-3 if isinstance(c, Freeform) else 1e-5) * self.cells.size
                for c in drawing.everything(view)
            ):
                break
        else:
            return
        logic = self.logic
        a, b, c, d = (
            self._occupied(cells[k])
            for k in ((False, False), (False, True), (True, False), (True, True))
        )
        smooth = logic.any([
            logic.neg(logic.any([logic.xor(a, b), logic.xor(c, d)])),
            logic.neg(logic.any([logic.xor(a, c), logic.xor(b, d)])),
        ])
        if smooth is True or ("smooth", smooth) in self.seen:
            return
        holds = logic.new()
        self.seen["smooth", smooth] = [holds, view.name, (at, at), 0]
        logic.clause(-holds, smooth)

    def _state(self, point):
        return self._occupied(self.cells.key(point))

    def _occupied(self, key):
        root = self.cells.find(key)
        if root not in self.occupied:
            self.occupied[root] = self.logic.new()
        return self.occupied[root]

    def _walk(self, grid, point, direction):
        """Follow a line of sight: surfaces as (depth, angle), and states between them."""
        view, cells = grid.view, self.cells
        lines = cells.grid[view.depth]
        spot = view.name, grid.interval(0, point[0]), grid.interval(1, point[1])
        if cells.plain(view, *spot[1:]):
            if spot not in self.columns:
                place = [0] * 3
                place[view.u], place[view.v] = spot[1:]
                states = [False]
                for place[view.depth] in range(len(lines) - 1):
                    states.append(self._occupied((tuple(place), WHOLE)))
                self.columns[spot] = [(d, 0.0) for d in lines], [*states, False]
            return self.columns[spot]
        stops = [(d, 0.0) for d in lines]
        for other in cells.views:
            if other is grid:
                continue
            side = 0 if other.view.u != view.depth else 1
            which = 0 if (other.view.u, other.view.v)[side] == view.u else 1
            value = point[which]
            n = other.interval(side, value)
            for m in range(len(lines) - 1):
                box = (n, m) if side == 0 else (m, n)
                for piece in other.pieces.get(box, ()):
                    if piece.extruded and piece.spans(side, value):
                        angle = math.atan(piece.slope(side, value) * direction[which])
                        stops.append((piece.at(side, value), angle))
        for surface in itertools.chain(*cells.rings.values(), cells.slopes):
            stops += surface.meets(view, point, direction)
        stops.sort()
        place = [0.0] * 3
        place[view.u], place[view.v] = point
        states = [False]
        for (a, _), (b, _) in zip(stops, stops[1:]):
            place[view.depth] = (a + b) / 2
            states.append(self._state(place))
        states.append(False)
        return stops, states

    def _sight(self, grid, point, normal):
        """What lies along the line of sight at a point on a fragment, nearest first.

        Returns ("edge", literal) where an edge between faces may be, and
        ("gap", (left, right)) for the states on both sides between surfaces.
        """
        logic, size = self.logic, self.cells.size
        sides = []
        for at in self._sides(grid, point, normal):
            if grid.region(*at) is None:
                sides.append(([], [False]))
            else:
                sides.append(self._walk(grid, at, normal))
        ends = []
        for depth in sorted(d for stops, _ in sides for d, _ in stops):
            if ends and depth - ends[-1] < 2e-6 * size:
                ends[-1] = depth
            else:
                ends.append(depth)
        order, index = [], [0, 0]
        for end in ends:
            turns = []
            for s, (stops, states) in enumerate(sides):
                faces = []  # [angle, state before, state after]
                while index[s] < len(stops) and stops[index[s]][0] <= end:
                    angle = stops[index[s]][1]
                    before, after = states[index[s]], states[index[s] + 1]
                    if faces and abs(faces[-1][0] - angle) < SAME_ANGLE:
                        faces[-1][2] = after
                    else:
                        faces.append([angle, before, after])
                    index[s] += 1
                turns.append([(a, logic.xor(x, y)) for a, x, y in faces])
            left, right = turns
            differ = []
            for angle, turn in left:
                match = [t for a, t in right if abs(a - angle) < SAME_ANGLE]
                differ.append(logic.xor(turn, match[0]) if match else turn)
            for angle, turn in right:
                if not any(abs(a - angle) < SAME_ANGLE for a, _ in left):
                    differ.append(turn)
            order.append(("edge", logic.any(differ)))
            order.append(("gap", tuple(states[i] for (_, states), i in zip(sides, index))))
        return order[::-1] if grid.view.near_is_high else order

    def _constrain(self, grid, point, normal, status, ends):
        logic = self.logic
        order = self._sight(grid, point, normal)
        signature = status, tuple(order)
        if signature in self.seen:
            return
        holds = logic.new()
        self.seen[signature] = [holds, grid.view.name, ends, status]
        drawn, shown, solid = [], [], []
        for kind, value in order:
            edge = value if kind == "edge" else logic.xor(*value)
            if edge is not False:
                drawn.append(edge)
                shown.append(logic.all([edge, *(logic.neg(s) for s in solid)]))
            if kind == "gap":
                both = logic.all(value)
                if both is not False:
                    solid.append(both)
        if status == 0:
            for edge in drawn:
                logic.clause(-holds, logic.neg(edge))
        elif status == VISIBLE:
            logic.clause(-holds, *shown)
        else:
            logic.clause(-holds, *drawn)
            for item in shown:
                logic.clause(-holds, logic.neg(item))

    def _unequal(self):
        """Literals that are true where two circles of one size differ in depth."""
        found = []
        for view in VIEWS:
            depths = self.cells.grid[view.depth]
            sizes = {}  # radius -> what is behind each circle
            for x, y, radius in self.cells.full_circles[view.name]:
                states = []
                for f in (0.013, 0.96):
                    place = [0.0] * 3
                    place[view.u], place[view.v] = x + f * radius * 0.8, y + f * radius * 0.6
                    for a, b in zip(depths, depths[1:]):
                        place[view.depth] = (a + b) / 2
                        states.append(self._state(place))
                sizes.setdefault(round(radius / (1e-5 * self.cells.size)), []).append(states)
            for columns in sizes.values():
                for one, two in zip(columns, columns[1:]):
                    found += [self.logic.xor(a, b) for a, b in zip(one, two)]
        return [x for x in found if not isinstance(x, bool)]

    def solve(self):
        """Every way to fill the cells that fits the drawing, up to the limit.

        If the drawing contradicts itself, `conflicts` lists the lines that the
        answers fail to explain, and there are as few of those as possible.
        """
        logic, found = self.logic, []
        solver = cp_model.CpSolver()
        solver.parameters.max_time_in_seconds = self.time_limit
        solver.parameters.num_workers = 4
        rules = list(self.seen.values())
        logic.model.minimize(sum(1 - logic.vars[r[0]] for r in rules))
        if solver.solve(logic.model) not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            return found
        self.conflicts = [r[1:] for r in rules if not solver.value(logic.vars[r[0]])]
        for r in rules:
            logic.clause(r[0] if solver.value(logic.vars[r[0]]) else -r[0])
        logic.model.clear_objective()

        volume = dict.fromkeys(self.occupied, 0.0)
        for key, amount in self.cells.volume.items():
            volume[self.cells.find(key)] += amount
        total = sum(volume.values())
        roots = [r for r, v in self.occupied.items() if v is not False]
        # Two answers count as different only if the difference is not a sliver.
        real = [r for r in roots if volume[r] > 1e-6 * total]
        # If there are several answers, start with those where equal circles are equal
        # holes, and of those with the ones that have the most material.
        unequal = [logic.literal(x) for x in self._unequal()]
        logic.model.maximize(
            sum(round(1e6 * volume[r] / total) * logic.literal(self.occupied[r]) for r in real)
            - 200_000 * sum(unequal)
        )
        while len(found) < self.max_solutions:
            solver.parameters.max_time_in_seconds = 10
            result = solver.solve(logic.model)
            if result not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
                self.complete = result == cp_model.INFEASIBLE
                break
            values = {r: bool(solver.value(logic.vars[self.occupied[r]])) for r in roots}
            values[None] = False
            found.append(values)
            logic.clause(*(-self.occupied[r] if values[r] else self.occupied[r] for r in real))
        return found
