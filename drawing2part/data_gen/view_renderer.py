"""Renders the views of a part as PNG line drawings."""

import os

from PIL import Image, ImageDraw


def render_views(part, output_dir: str, part_name: str, image_size: int = 256) -> dict:
    """
    Draw the front, top, right and isometric views as line drawings.

    Every edge is drawn as a solid line, including hidden ones, and each view is
    scaled to fit the image, so absolute size cannot be read from the result.
    Returns a dict mapping view name to image path.
    """
    # Get bounding box via build123d
    bb = part.bounding_box()
    xmin, ymin, zmin = bb.min.X, bb.min.Y, bb.min.Z
    xmax, ymax, zmax = bb.max.X, bb.max.Y, bb.max.Z
    extent = max(xmax - xmin, ymax - ymin, zmax - zmin) * 1.2
    if extent <= 0:
        extent = 1.0

    # Collect all edge polylines in 3D using build123d's native API
    edges_3d = []
    for edge in part.edges():
        try:
            # Sample 12 points along the edge using the @ operator
            n = 12
            pts = []
            for i in range(n + 1):
                t = i / n
                p = edge @ t  # returns a Vector
                pts.append((p.X, p.Y, p.Z))
            if len(pts) >= 2:
                edges_3d.append(pts)
        except Exception:
            # Fallback: just use start/end vertices
            try:
                verts = edge.vertices()
                if len(verts) >= 2:
                    pts = [(v.X, v.Y, v.Z) for v in verts]
                    edges_3d.append(pts)
            except Exception:
                pass

    # Projection functions
    projections = {
        "front": lambda p: (p[0], p[2]),   # XZ
        "top":   lambda p: (p[0], p[1]),    # XY
        "right": lambda p: (-p[1], p[2]),   # YZ
        "iso":   lambda p: ((p[0] - p[1]) * 0.866025, (p[0] + p[1]) * 0.5 + p[2]), # Isometric 3D view
    }

    os.makedirs(output_dir, exist_ok=True)
    paths = {}

    for view_name, proj_fn in projections.items():
        # Create a new white image
        img = Image.new("L", (image_size, image_size), color=255)
        draw = ImageDraw.Draw(img)

        # Calculate 2D center to scale and center the drawing
        all_pts = []
        for edge in edges_3d:
            all_pts.extend([proj_fn(p) for p in edge])
        
        if all_pts:
            xs_pts, ys_pts = zip(*all_pts)
            cx_2d = (min(xs_pts) + max(xs_pts)) / 2
            cy_2d = (min(ys_pts) + max(ys_pts)) / 2
        else:
            cx_2d, cy_2d = 0.0, 0.0

        # Scale factor to fit extent into 90% of image size
        scale = (image_size * 0.9) / extent

        def to_img_coords(p2d):
            # Shift center to image center, scale, and invert Y (image coordinates go top-to-bottom)
            img_x = (p2d[0] - cx_2d) * scale + (image_size / 2)
            img_y = (image_size / 2) - (p2d[1] - cy_2d) * scale
            return (img_x, img_y)

        # Draw all edges
        for edge in edges_3d:
            projected = [to_img_coords(proj_fn(p)) for p in edge]
            for j in range(len(projected) - 1):
                draw.line([projected[j], projected[j+1]], fill=0, width=2)

        path = os.path.join(output_dir, f"{part_name}_{view_name}.png")
        img.save(path)
        paths[view_name] = path

    return paths
