"""Shape comparison metrics, computed on the solids themselves."""


def _volume(shape) -> float:
    if shape is None:
        return 0.0
    if hasattr(shape, "solids"):
        return sum(s.volume for s in shape.solids())
    return sum(_volume(s) for s in shape)


def sampled_iou(a, b, count=4000) -> float:
    """Intersection over union estimated from random points."""
    import random

    boxes = [s.bounding_box() for s in (a, b)]
    low = [min(getattr(x.min, n) for x in boxes) for n in "XYZ"]
    high = [max(getattr(x.max, n) for x in boxes) for n in "XYZ"]
    rng = random.Random(0)
    both = either = 0
    for _ in range(count):
        p = tuple(rng.uniform(*r) for r in zip(low, high))
        x, y = (any(s.is_inside(p) for s in shape.solids()) for shape in (a, b))
        both += x and y
        either += x or y
    return both / either if either else 0.0


def _common(a, b, tolerance=0.0) -> float | None:
    """Volume that two solids share, or None if the CAD kernel gets it wrong.

    The kernel can return an empty intersection for solids whose faces nearly
    coincide. The union gives a second value for the same volume, so the two are
    compared.
    """
    from build123d import Compound
    from nanocct.BRepAlgoAPI import BRepAlgoAPI_Common, BRepAlgoAPI_Fuse
    from nanocct.NCollection import NCollection_List
    from nanocct.TopoDS import TopoDS_Shape

    def run(operation):
        for put, solids in (
            (operation.SetArguments, a.solids()),
            (operation.SetTools, b.solids()),
        ):
            shapes = NCollection_List[TopoDS_Shape]()
            for solid in solids:
                shapes.Append(solid.wrapped)
            put(shapes)
        operation.SetFuzzyValue(tolerance)
        operation.Build()
        if operation.HasErrors():
            return None
        return _volume(Compound(operation.Shape()))

    common, union = run(BRepAlgoAPI_Common()), run(BRepAlgoAPI_Fuse())
    if common is None or union is None:
        return None
    va, vb = _volume(a), _volume(b)
    return common if abs(va + vb - union - common) <= 1e-4 * max(va, vb) else None


def compare(a, b) -> tuple[float, bool]:
    """Intersection over union of two solids, and whether it is exact.

    The value comes from boolean operations.

    If the kernel fails, it tries again with a small tolerance. Only if that
    fails too is the result estimated from points. An estimate can't show that two
    solids are equal, so it never gives more than 0.999.
    """
    va, vb = _volume(a), _volume(b)
    if va <= 0 or vb <= 0:
        return 0.0, True
    size = max(va, vb) ** (1 / 3)
    for tolerance in (0.0, 1e-6 * size, 1e-5 * size):
        common = _common(a, b, tolerance)
        if common is not None:
            return common / (va + vb - common), True
    return min(sampled_iou(a, b), 0.999), False


def volumetric_iou(a, b) -> float:
    """Intersection over union of two solids. See `compare`."""
    return compare(a, b)[0]


def scale_free_iou(pred, target) -> float:
    """IoU after centring both solids and matching their longest side.

    The rendered views are scaled to fit the image, so absolute size cannot be
    read from them. This separates shape errors from that missing information.
    """
    from build123d import Pos, scale

    def centred(part):
        box = part.bounding_box()
        c = box.center()
        return Pos(-c.X, -c.Y, -c.Z) * part, max(box.size.X, box.size.Y, box.size.Z)

    p, p_len = centred(pred)
    t, t_len = centred(target)
    if p_len <= 0 or t_len <= 0:
        return 0.0
    return volumetric_iou(scale(p, by=t_len / p_len), t)
