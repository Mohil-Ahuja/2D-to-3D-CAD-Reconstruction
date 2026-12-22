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


def volumetric_iou(a, b) -> float:
    """Exact intersection over union of two solids, from boolean operations.

    The CAD kernel can return an empty intersection for solids whose faces
    nearly coincide. The union gives a second value for the same volume, and
    if the two disagree the result is estimated from points instead.
    """
    va, vb = _volume(a), _volume(b)
    if va <= 0 or vb <= 0:
        return 0.0
    common = _volume(a & b)
    if abs(va + vb - _volume(a + b) - common) > 1e-4 * max(va, vb):
        return sampled_iou(a, b)
    return common / (va + vb - common)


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
