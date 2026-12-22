"""Shape comparison metrics, computed on the solids themselves."""


def _volume(shape) -> float:
    if shape is None:
        return 0.0
    if hasattr(shape, "solids"):
        return sum(s.volume for s in shape.solids())
    return sum(_volume(s) for s in shape)


def volumetric_iou(a, b) -> float:
    """Exact intersection over union of two solids, from a boolean intersection."""
    va, vb = _volume(a), _volume(b)
    if va <= 0 or vb <= 0:
        return 0.0
    common = _volume(a & b)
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
