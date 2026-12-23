"""Three-view line drawings: visible and hidden edges at true scale."""

import math
from dataclasses import dataclass, field

HIDDEN, VISIBLE = 1, 2


@dataclass(frozen=True)
class View:
    name: str
    u: int  # model axis that runs to the right
    v: int  # model axis that runs up
    depth: int  # model axis that points along the line of sight
    near_is_high: bool  # True if the viewer is on the positive side of `depth`


VIEWS = (
    View("front", 0, 2, 1, False),
    View("top", 0, 1, 2, True),
    View("right", 1, 2, 0, True),
)


@dataclass(frozen=True)
class Line:
    p: tuple
    q: tuple
    kind: int


@dataclass(frozen=True)
class Arc:
    """An arc that runs counterclockwise from angle `start` over `sweep` radians."""

    center: tuple
    radius: float
    start: float
    sweep: float
    kind: int

    def point(self, angle):
        return (
            self.center[0] + self.radius * math.cos(angle),
            self.center[1] + self.radius * math.sin(angle),
        )

    @property
    def ends(self):
        return self.point(self.start), self.point(self.start + self.sweep)

    def contains_angle(self, angle, tol=1e-9):
        turn = (angle - self.start) % (2 * math.pi)
        return turn <= self.sweep + tol or turn >= 2 * math.pi - tol


@dataclass(frozen=True)
class Freeform:
    """Any other curve, as points along it. Used for checking, not for solving."""

    points: tuple
    kind: int


@dataclass
class Drawing:
    front: list = field(default_factory=list)
    top: list = field(default_factory=list)
    right: list = field(default_factory=list)
    freeform: dict = field(default_factory=dict)  # view name -> curves
    optional: dict = field(default_factory=dict)  # view name -> lines one may leave out

    def add(self, name, curve):
        if isinstance(curve, Freeform):
            self.freeform.setdefault(name, []).append(curve)
        else:
            getattr(self, name).append(curve)

    def curves(self, view: View) -> list:
        """The lines and arcs of a view."""
        return getattr(self, view.name)

    def everything(self, view: View) -> list:
        return self.curves(view) + self.freeform.get(view.name, [])


def _touching(part):
    """Straight edges at which all faces are parallel, as their two end points.

    An example is the line where a round pocket only just touches a flat wall. Some
    programs draw it and some do not, also for the same part built in another way.
    """
    from build123d import GeomType

    around = {}
    for face in part.faces():
        for edge in face.edges():
            if edge.geom_type == GeomType.LINE:
                around.setdefault(edge, []).append(face)
    found = []
    for edge, faces in around.items():
        middle = edge.position_at(0.5)
        normals = [face.normal_at(middle) for face in faces]
        if len(faces) > 1 and all(abs(normals[0].dot(n)) > 1 - 1e-9 for n in normals[1:]):
            found.append((tuple(edge.position_at(0)), tuple(edge.position_at(1))))
    return found


def _round_outlines(part, view):
    """Circles that edges on round faces follow in a view."""
    from build123d import GeomType
    from nanocct.BRepAdaptor import BRepAdaptor_Surface

    circles = []
    for face in part.faces():
        if face.geom_type == GeomType.CYLINDER:
            pipe = BRepAdaptor_Surface(face.wrapped).Cylinder()
            c, d = pipe.Location(), pipe.Axis().Direction()
            c, d = (c.X(), c.Y(), c.Z()), (d.X(), d.Y(), d.Z())
            if abs(d[view.depth]) > 1 - 1e-9:
                circles.append(((c[view.u], c[view.v]), pipe.Radius()))
        elif face.geom_type == GeomType.SPHERE:
            ball = BRepAdaptor_Surface(face.wrapped).Sphere()
            c = ball.Location()
            c = c.X(), c.Y(), c.Z()
            circles.append(((c[view.u], c[view.v]), ball.Radius()))
        elif face.geom_type == GeomType.TORUS:
            ring = BRepAdaptor_Surface(face.wrapped).Torus()
            c, d = ring.Location(), ring.Axis().Direction()
            c, d = (c.X(), c.Y(), c.Z()), (d.X(), d.Y(), d.Z())
            big, small = ring.MajorRadius(), ring.MinorRadius()
            middle = c[view.u], c[view.v]
            if abs(d[view.depth]) > 1 - 1e-9:
                circles += [(middle, big + small), (middle, abs(big - small))]
            for axis, (x, y) in ((view.u, (0, 1)), (view.v, (1, 0))):
                if abs(d[axis]) > 1 - 1e-9:
                    circles += [
                        ((middle[0] + s * big * x, middle[1] + s * big * y), small)
                        for s in (1, -1)
                    ]
    return circles


def _as_arc(points, kind, circles):
    """The arc that a free curve follows, if it is one of the circles."""
    fits = []
    for center, radius in circles:
        if radius <= 0:
            continue
        # The kernel approximates these curves, sometimes only roughly.
        off = max(abs(math.dist(p, center) - radius) for p in points) / radius
        if off < 1e-2:
            fits.append((off, center, radius))
    if fits:
        _, center, radius = min(fits)
        angles = [math.atan2(p[1] - center[1], p[0] - center[0]) for p in points]
        full = 2 * math.pi
        turns = [(b - a + math.pi) % full - math.pi for a, b in zip(angles, angles[1:])]
        sweep = sum(turns)
        if math.dist(points[0], points[-1]) < 1e-6 * radius:
            sweep = full
        return Arc(center, radius, angles[0] + min(0, sweep), abs(sweep), kind)
    return None


def _convert(edge, kind, circles=()):
    from build123d import GeomType

    p, q = edge.position_at(0), edge.position_at(1)
    if edge.geom_type == GeomType.LINE:
        return Line((p.X, p.Y), (q.X, q.Y), kind)
    if edge.geom_type == GeomType.CIRCLE:
        c, m = edge.arc_center, edge.position_at(0.5)
        a, b, mid = (math.atan2(t.Y - c.Y, t.X - c.X) for t in (p, q, m))
        full = 2 * math.pi
        if (p - q).length < 1e-9 * max(1.0, edge.radius):
            return Arc((c.X, c.Y), edge.radius, a, full, kind)
        if (mid - a) % full > (b - a) % full:
            a, b = b, a
        return Arc((c.X, c.Y), edge.radius, a, (b - a) % full, kind)
    points = [edge.position_at(i / 24) for i in range(25)]
    points = tuple((t.X, t.Y) for t in points)
    return _as_arc(points, kind, circles) or Freeform(points, kind)


def draw(part) -> Drawing:
    """Project a solid into front, top and right views with hidden lines removed.

    Edges between tangent faces are left out, as is usual in part drawings.
    """
    from build123d import Edge, Vector
    from nanocct.BRepLib import BRepLib
    from nanocct.BRepTools import BRepTools
    from nanocct.gp import gp_Ax2
    from nanocct.HLRAlgo import HLRAlgo_Projector
    from nanocct.HLRBRep import HLRBRep_Algo, HLRBRep_HLRToShape
    from nanocct.TopAbs import TopAbs_ShapeEnum
    from nanocct.TopExp import TopExp_Explorer

    if not part.solids():
        raise ValueError("There is no solid part in this file.")
    # Boolean operations can leave loose edges inside a face. They bound nothing.
    BRepTools.RemoveInternals_s(part.wrapped)
    # Mark smooth joins, such as the seam of a cylinder, so they are not drawn.
    BRepLib.EncodeRegularity_s(part.wrapped, 1e-4)
    drawing, touching = Drawing(), _touching(part)
    for view in VIEWS:
        drawing.optional[view.name] = [
            Line((p[view.u], p[view.v]), (q[view.u], q[view.v]), HIDDEN) for p, q in touching
        ]
        circles = _round_outlines(part, view)
        toward = [0, 0, 0]
        toward[view.depth] = 1 if view.near_is_high else -1
        right = [0, 0, 0]
        right[view.u] = 1
        frame = gp_Ax2(
            Vector(0, 0, 0).to_pnt(), Vector(*toward).to_dir(), Vector(*right).to_dir()
        )
        algo = HLRBRep_Algo()
        algo.Add(part.wrapped)
        algo.Projector(HLRAlgo_Projector(frame))
        algo.Update()
        algo.Hide()
        shapes = HLRBRep_HLRToShape(algo)
        for kind, groups in (
            (VISIBLE, (shapes.VCompound(), shapes.OutLineVCompound())),
            (HIDDEN, (shapes.HCompound(), shapes.OutLineHCompound())),
        ):
            for group in groups:
                if group.IsNull():
                    continue
                BRepLib.BuildCurves3d_s(group, 1e-7)
                explorer = TopExp_Explorer(group, TopAbs_ShapeEnum.TopAbs_EDGE)
                while explorer.More():
                    edge = Edge(explorer.Current())
                    explorer.Next()
                    if edge.length < 1e-6:
                        continue
                    drawing.add(view.name, _convert(edge.to_analytic(), kind, circles))
    return drawing
