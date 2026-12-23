"""Pictures of drawings and parts."""

import math

import numpy as np

from drawing2part.exact.drawing import VIEWS, VISIBLE, Arc, Line
from drawing2part.exact.tidy import tidy


def _points(curve, count=48):
    if isinstance(curve, Line):
        return [curve.p, curve.q]
    if isinstance(curve, Arc):
        return [curve.point(curve.start + curve.sweep * i / count) for i in range(count + 1)]
    return list(curve.points)


def drawing_to_svg(drawing, width=640):
    """The three views in third-angle layout, with hidden lines dashed."""
    lines = {
        v.name: [
            (c.kind, _points(c))
            for c in tidy(drawing.curves(v), 1e-6) + list(drawing.freeform.get(v.name, []))
        ]
        for v in VIEWS
    }
    box = {
        name: [f(p[n] for _, points in found for p in points) for f in (min, max) for n in (0, 1)]
        for name, found in lines.items()
    }
    front, top, right = (box[v.name] for v in VIEWS)
    size = max(b - a for x in box.values() for a, b in zip(x[:2], x[2:]))
    gap = 0.12 * size
    # The top view goes above the front view and the right view next to it.
    move = {
        "front": (0, 0),
        "top": (front[0] - top[0], front[3] + gap - top[1]),
        "right": (front[2] + gap - right[0], front[1] - right[1]),
    }
    left, low = front[0] - gap / 2, front[1] - gap / 2
    wide = front[2] - front[0] + right[2] - right[0] + 2 * gap
    tall = front[3] - front[1] + top[3] - top[1] + 2 * gap
    scale = width / wide
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{tall * scale:.0f}" '
        f'viewBox="0 0 {width} {tall * scale:.1f}" fill="none" stroke-linecap="round">',
        '<rect width="100%" height="100%" fill="#fff"/>',
    ]
    for hidden in (True, False):  # visible lines go on top
        style = (
            'stroke="#8a94a0" stroke-width="1.2" stroke-dasharray="6 4"' if hidden
            else 'stroke="#1b1f24" stroke-width="1.8"'
        )
        for name, found in lines.items():
            x0, y0 = move[name]
            for kind, points in found:
                if (kind == VISIBLE) == hidden:
                    continue
                spots = " ".join(
                    f"{(x + x0 - left) * scale:.2f},{(tall - (y + y0 - low)) * scale:.2f}"
                    for x, y in points
                )
                out.append(f'<polyline points="{spots}" {style}/>')
    return "\n".join([*out, "</svg>"])


def part_to_image(part, width=640, height=520, turn=-58, tilt=32, color=(92, 146, 204)):
    """A shaded picture of a part with its edges, as a PIL image."""
    from build123d import GeomType, Vector
    from PIL import Image, ImageDraw

    fine = 3  # draw larger, then shrink, for smooth edges
    wide, tall = width * fine, height * fine
    turn, tilt = math.radians(turn), math.radians(tilt)
    eye = np.array([
        math.cos(tilt) * math.cos(turn), math.cos(tilt) * math.sin(turn), math.sin(tilt)
    ])
    across = np.array([-math.sin(turn), math.cos(turn), 0.0])
    axes = np.array([across, np.cross(eye, across), eye])
    box = part.bounding_box()
    corners = np.array([
        (x, y, z) for x in (box.min.X, box.max.X)
        for y in (box.min.Y, box.max.Y) for z in (box.min.Z, box.max.Z)
    ]) @ axes.T
    low, high = corners.min(0), corners.max(0)
    scale = 0.92 * min(wide / (high[0] - low[0]), tall / (high[1] - low[1]))
    middle = (low + high) / 2

    def place(points):
        p = (np.asarray(points) @ axes.T - middle) * scale
        return np.stack([p[..., 0] + wide / 2, tall / 2 - p[..., 1], p[..., 2]], -1)

    image = np.full((tall, wide, 3), 255.0)
    depth = np.full((tall, wide), -np.inf)
    lights = ((0.75, (0.35, -0.65, 0.68)), (0.25, (0.9, 0.2, 0.3)))
    size = max(box.size.X, box.size.Y, box.size.Z)
    for face in part.faces():
        spots, triangles = face.tessellate(size / 2000, 0.1)
        spots = np.array([tuple(p) for p in spots])
        flat = face.normal_at() if face.geom_type == GeomType.PLANE else None
        for triangle in triangles:
            corner = spots[list(triangle)]
            normal = np.array(tuple(flat or face.normal_at(Vector(*corner.mean(0)))))
            if normal @ eye <= 0:
                continue
            shade = 0.5 + 0.75 * sum(
                w * max(0.0, normal @ np.array(d)) / math.hypot(*d) for w, d in lights
            )
            _fill(image, depth, place(corner), np.minimum(np.array(color) * shade + 18, 255))
    picture = Image.fromarray(image.astype(np.uint8))
    pen = ImageDraw.Draw(picture)
    for edge in part.edges():
        count = 1 if edge.geom_type == GeomType.LINE else 48
        ends = place([tuple(edge.position_at(i / count)) for i in range(count + 1)])
        steps = max(2, int(np.abs(np.diff(ends[:, :2], axis=0)).sum() / fine))
        t = np.linspace(0, count, steps + 1)
        path = np.stack([np.interp(t, range(count + 1), ends[:, n]) for n in range(3)], -1)
        # Show only what no face hides.
        x = np.clip(path[:, 0].round().astype(int), 0, wide - 1)
        y = np.clip(path[:, 1].round().astype(int), 0, tall - 1)
        around = np.stack([
            depth[np.clip(y + j, 0, tall - 1), np.clip(x + i, 0, wide - 1)]
            for i, j in ((0, 0), (3, 0), (-3, 0), (0, 3), (0, -3))
        ]).min(0)
        seen = path[:, 2] > around - 3 * fine
        for n in np.flatnonzero(seen[:-1] & seen[1:]):
            pen.line(
                [tuple(path[n, :2]), tuple(path[n + 1, :2])], fill="#16324f", width=2 * fine - 1
            )
    return picture.resize((width, height), Image.LANCZOS)


def _fill(image, depth, corners, color):
    """Draw one triangle where nothing nearer has been drawn."""
    (ax, ay, az), (bx, by, bz), (cx, cy, cz) = corners
    area = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
    if abs(area) < 1e-9:
        return
    tall, wide = depth.shape
    x0, y0 = np.maximum(corners[:, :2].min(0).astype(int), 0)
    x1, y1 = np.minimum(corners[:, :2].max(0).astype(int) + 2, (wide, tall))
    x, y = np.meshgrid(np.arange(x0, x1), np.arange(y0, y1))
    u = ((by - cy) * (x - cx) + (cx - bx) * (y - cy)) / area
    v = ((cy - ay) * (x - cx) + (ax - cx) * (y - cy)) / area
    z = u * az + v * bz + (1 - u - v) * cz
    near = depth[y0:y1, x0:x1]
    inside = (u >= -0.01) & (v >= -0.01) & (u + v <= 1.01) & (z > near)
    near[inside] = z[inside]
    image[y0:y1, x0:x1][inside] = color
