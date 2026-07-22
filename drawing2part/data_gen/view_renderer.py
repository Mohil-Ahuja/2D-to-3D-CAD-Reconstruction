# Orthographic View Renderer — generates front/top/right engineering views.
#
# Primary path: OpenCASCADE HLR via OCP (cadquery's OCCT wrapper)
# Fallback path: edge tessellation + matplotlib projection
#
# Each view is rendered as a 256×256 grayscale PNG with:
#   - Solid black lines for visible edges
#   - Dashed gray lines for hidden edges

import math
import os
from typing import List, Tuple

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np


# ---------------------------------------------------------------------------
# View definitions: (name, projection direction, up direction)
# HLR projects along the 'direction' vector.
# ---------------------------------------------------------------------------
VIEW_CONFIGS = {
    "front":  {"dir": (0, -1, 0), "up": (0, 0, 1), "label": "Front (XZ)"},
    "top":    {"dir": (0, 0, -1), "up": (0, 1, 0), "label": "Top (XY)"},
    "right":  {"dir": (1, 0, 0),  "up": (0, 0, 1), "label": "Right (YZ)"},
}


def render_views_hlr(part, output_dir: str, part_name: str,
                     image_size: int = 256) -> dict:
    """
    Render 3 orthographic views using OpenCASCADE Hidden Line Removal.
    Returns dict mapping view_name → image_path.
    """
    from OCP.gp import gp_Dir, gp_Pnt, gp_Ax2
    from OCP.HLRBRep import HLRBRep_Algo, HLRBRep_HLRToShape
    from OCP.HLRAlgo import HLRAlgo_Projector
    from OCP.BRepMesh import BRepMesh_IncrementalMesh
    from OCP.TopoDS import TopoDS_Edge
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopAbs import TopAbs_EDGE
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.GCPnts import GCPnts_UniformDeflection
    from OCP.Bnd import Bnd_Box
    from OCP.BRepBndLib import BRepBndLib

    shape = part.wrapped if hasattr(part, "wrapped") else part

    # Mesh the shape for HLR
    BRepMesh_IncrementalMesh(shape, 0.1)

    # Get bounding box for normalization
    bbox = Bnd_Box()
    BRepBndLib.Add_s(shape, bbox)
    xmin, ymin, zmin, xmax, ymax, zmax = bbox.Get()
    extent = max(xmax - xmin, ymax - ymin, zmax - zmin) * 1.2

    os.makedirs(output_dir, exist_ok=True)
    paths = {}

    for view_name, config in VIEW_CONFIGS.items():
        dx, dy, dz = config["dir"]
        ux, uy, uz = config["up"]

        # Set up HLR
        hlr = HLRBRep_Algo()
        hlr.Add(shape)

        projector = HLRAlgo_Projector(
            gp_Ax2(gp_Pnt(0, 0, 0), gp_Dir(dx, dy, dz), gp_Dir(ux, uy, uz))
        )
        hlr.Projector(projector)
        hlr.Update()
        hlr.Hide()

        hlr_shapes = HLRBRep_HLRToShape(hlr)

        # Extract edges
        def edges_to_polylines(compound):
            """Convert a TopoDS_Compound of edges to list of polylines."""
            lines = []
            if compound.IsNull():
                return lines
            from OCP.TopoDS import TopoDS
            explorer = TopExp_Explorer(compound, TopAbs_EDGE)
            while explorer.More():
                try:
                    edge = TopoDS.Edge_s(explorer.Current())
                    curve = BRepAdaptor_Curve(edge)
                    discretizer = GCPnts_UniformDeflection(curve, 0.05)
                    if discretizer.IsDone():
                        pts = []
                        for i in range(1, discretizer.NbPoints() + 1):
                            p = discretizer.Value(i)
                            pts.append((p.X(), p.Y()))
                        if len(pts) >= 2:
                            lines.append(pts)
                except Exception:
                    pass
                explorer.Next()
            return lines

        visible_lines = edges_to_polylines(hlr_shapes.VCompound())
        hidden_lines = edges_to_polylines(hlr_shapes.HCompound())
        # Also get outlines
        outline_lines = edges_to_polylines(hlr_shapes.OutLineVCompound())
        visible_lines.extend(outline_lines)

        # Render with matplotlib
        fig, ax = plt.subplots(1, 1, figsize=(image_size / 72, image_size / 72),
                               dpi=72)
        ax.set_facecolor("white")
        ax.set_aspect("equal")
        ax.axis("off")

        for polyline in visible_lines:
            xs, ys = zip(*polyline)
            ax.plot(xs, ys, "k-", linewidth=1.2)

        for polyline in hidden_lines:
            xs, ys = zip(*polyline)
            ax.plot(xs, ys, color="gray", linestyle="--", linewidth=0.6,
                    dashes=(4, 3))

        # Set limits based on bounding box projected center
        all_pts = []
        for polyline in visible_lines + hidden_lines:
            all_pts.extend(polyline)
        if all_pts:
            xs_pts, ys_pts = zip(*all_pts)
            cx_2d = (min(xs_pts) + max(xs_pts)) / 2
            cy_2d = (min(ys_pts) + max(ys_pts)) / 2
            half = extent / 2
            ax.set_xlim(cx_2d - half, cx_2d + half)
            ax.set_ylim(cy_2d - half, cy_2d + half)
        else:
            half = extent / 2
            ax.set_xlim(-half, half)
            ax.set_ylim(-half, half)

        path = os.path.join(output_dir, f"{part_name}_{view_name}.png")
        fig.savefig(path, dpi=72, bbox_inches="tight", pad_inches=0.05,
                    facecolor="white")
        plt.close(fig)
        paths[view_name] = path

    return paths


def render_views_fallback(part, output_dir: str, part_name: str,
                          image_size: int = 256) -> dict:
    """
    Fallback renderer: uses build123d's native edge API to get 3D polylines,
    then projects and draws them onto front/top/right planes using Pillow.
    Bypasses Matplotlib completely to avoid DLL conflicts and segfaults.
    """
    from PIL import Image, ImageDraw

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


def render_views(part, output_dir: str, part_name: str,
                 image_size: int = 256) -> dict:
    """
    Render orthographic views using build123d's native edge API and Pillow.
    """
    paths = render_views_fallback(part, output_dir, part_name, image_size)
    
    # Add dimension annotations
    if "front" in paths:
        _add_dimension_annotations(part, paths["front"], part_name, "front")
    if "top" in paths:
        _add_dimension_annotations(part, paths["top"], part_name, "top")
    if "right" in paths:
        _add_dimension_annotations(part, paths["right"], part_name, "right")
    
    return paths


def _add_dimension_annotations(part, image_path: str, part_name: str, view_name: str):
    """Add dimension annotations to rendered views."""
    try:
        from PIL import Image, ImageDraw, ImageFont
        
        # Open the image
        img = Image.open(image_path).convert("RGB")
        draw = ImageDraw.Draw(img)
        
        # Get bounding box
        from OCP.Bnd import Bnd_Box
        from OCP.BRepBndLib import BRepBndLib
        
        shape = part.wrapped if hasattr(part, "wrapped") else part
        bbox = Bnd_Box()
        BRepBndLib.Add_s(shape, bbox)
        xmin, ymin, zmin, xmax, ymax, zmax = bbox.Get()
        
        # Calculate center
        width = xmax - xmin
        height = ymax - ymin
        depth = zmax - zmin
        center_x = (xmin + xmax) / 2
        center_y = (ymin + ymax) / 2
        
        # Try to load a font (fallback to default if not available)
        try:
            font = ImageFont.truetype("arial.ttf", 20)
        except:
            try:
                font = ImageFont.truetype("Arial.ttf", 20)
            except:
                font = ImageFont.load_default()
        
        # Add overall dimensions annotation
        dimensions_text = f"W:{width:.1f} H:{height:.1f} D:{depth:.1f}mm"
        draw.text((10, 10), dimensions_text, fill=(255, 255, 255), font=font)
        
        # Save modified image
        img.save(image_path)
        
    except Exception:
        # If annotation fails, just keep the original image
        pass


def get_part_dimensions(part):
    """Get bounding box dimensions of a part."""
    try:
        from OCP.Bnd import Bnd_Box
        from OCP.BRepBndLib import BRepBndLib
        
        shape = part.wrapped if hasattr(part, "wrapped") else part
        bbox = Bnd_Box()
        BRepBndLib.Add_s(shape, bbox)
        
        xmin, ymin, zmin, xmax, ymax, zmax = bbox.Get()
        
        return {
            "width": xmax - xmin,
            "height": ymax - ymin,
            "depth": zmax - zmin,
            "x_min": xmin,
            "y_min": ymin,
            "z_min": zmin,
            "x_max": xmax,
            "y_max": ymax,
            "z_max": zmax
        }
    except Exception:
        return {"width": 0, "height": 0, "depth": 0, "x_min": 0, "y_min": 0, "z_min": 0, "x_max": 0, "y_max": 0, "z_max": 0}

