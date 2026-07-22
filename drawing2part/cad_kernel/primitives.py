from build123d import *
from build123d import Line as Build123dLine
import numpy as np


def create_block_with_hole():
    """1. Block with through-hole"""
    with BuildPart() as part:
        Box(20, 30, 10)
        with BuildSketch(part.faces().sort_by(Axis.Z)[-1]):
            Circle(3)
        extrude(amount=-10, mode=Mode.SUBTRACT)
    
    op_sequence = [
        {"type": "new_sketch", "plane": "XY", "origin": [0, 0, -5]},
        {"type": "rect", "cx": 0.0, "cy": 0.0, "w": 20.0, "h": 30.0},
        {"type": "end_sketch"},
        {"type": "extrude", "distance": 10.0, "direction": "up"},
        {"type": "new_sketch", "plane": "XY", "origin": [0, 0, 5]},
        {"type": "circle", "cx": 0.0, "cy": 0.0, "r": 3.0},
        {"type": "end_sketch"},
        {"type": "cut", "distance": 10.0, "direction": "down"}
    ]
    return part.part, op_sequence

def create_l_bracket():
    """2. L-bracket"""
    with BuildPart() as part:
        with BuildSketch() as sketch:
            Rectangle(30, 10, align=(Align.MIN, Align.MIN))
            Rectangle(10, 40, align=(Align.MIN, Align.MIN))
        extrude(amount=10)
    
    op_sequence = [
        {"type": "new_sketch", "plane": "XY", "origin": [0, 0, 0]},
        {"type": "rect", "cx": 15.0, "cy": 5.0, "w": 30.0, "h": 10.0},
        {"type": "rect", "cx": 5.0, "cy": 20.0, "w": 10.0, "h": 40.0},
        {"type": "end_sketch"},
        {"type": "extrude", "distance": 10.0, "direction": "up"}
    ]
    return part.part, op_sequence

def create_bolt_circle_flange():
    """3. Bolt-circle flange"""
    with BuildPart() as part:
        Cylinder(radius=20, height=5)
        with BuildSketch(part.faces().sort_by(Axis.Z)[-1]):
            with PolarLocations(radius=15, count=6):
                Circle(2)
            Circle(5) # center hole
        extrude(amount=-5, mode=Mode.SUBTRACT)
    
    op_sequence = [
        {"type": "new_sketch", "plane": "XY", "origin": [0, 0, -2.5]},
        {"type": "circle", "cx": 0.0, "cy": 0.0, "r": 20.0},
        {"type": "end_sketch"},
        {"type": "extrude", "distance": 5.0, "direction": "up"},
        {"type": "new_sketch", "plane": "XY", "origin": [0, 0, 2.5]},
        {"type": "polar_pattern", "count": 6, "axis": "Z", "center": [0, 0, 0], "radius": 15.0, "shape": "circle", "r": 2.0},
        {"type": "circle", "cx": 0.0, "cy": 0.0, "r": 5.0},
        {"type": "end_sketch"},
        {"type": "cut", "distance": 5.0, "direction": "down"}
    ]
    return part.part, op_sequence

def create_keyed_shaft():
    """4. Keyed shaft"""
    with BuildPart() as part:
        Cylinder(radius=10, height=40)
        with BuildSketch(Plane.XZ.offset(10)): # tangent to side face
            with Locations((0, 0)): # center of face
                Rectangle(4, 20)
        extrude(amount=-2, mode=Mode.SUBTRACT)
        
    op_sequence = [
        {"type": "new_sketch", "plane": "XZ", "origin": [0, 0, -20]},
        {"type": "circle", "cx": 0.0, "cy": 0.0, "r": 10.0},
        {"type": "end_sketch"},
        {"type": "extrude", "distance": 40.0, "direction": "up"},
        {"type": "new_sketch", "plane": "YZ", "origin": [0, 10, 0]},
        {"type": "rect", "cx": 0.0, "cy": 0.0, "w": 4.0, "h": 20.0},
        {"type": "end_sketch"},
        {"type": "cut", "distance": 2.0, "direction": "down"}
    ]
    return part.part, op_sequence

def create_filleted_plate():
    """5. Filleted plate"""
    with BuildPart() as part:
        Box(40, 40, 5)
        edges = part.edges().filter_by(Axis.Z)
        fillet(edges, radius=5)
        with BuildSketch(part.faces().sort_by(Axis.Z)[-1]):
            with GridLocations(20, 20, 2, 2):
                Circle(2)
        extrude(amount=-5, mode=Mode.SUBTRACT)

    op_sequence = [
        {"type": "new_sketch", "plane": "XY", "origin": [0, 0, -2.5]},
        {"type": "rect", "cx": 0.0, "cy": 0.0, "w": 40.0, "h": 40.0},
        {"type": "end_sketch"},
        {"type": "extrude", "distance": 5.0, "direction": "up"},
        {"type": "fillet", "radius": 5.0, "edge_selector": "Z_axes"},
        {"type": "new_sketch", "plane": "XY", "origin": [0, 0, 2.5]},
        {"type": "rect_pattern", "dx": 20, "dy": 20, "nx": 2, "ny": 2, "shape": "circle", "r": 2.0},
        {"type": "end_sketch"},
        {"type": "cut", "distance": 5.0, "direction": "down"}
    ]
    return part.part, op_sequence

def get_all_primitives():
    return [
        ("block_with_hole", create_block_with_hole),
        ("l_bracket", create_l_bracket),
        ("bolt_circle_flange", create_bolt_circle_flange),
        ("keyed_shaft", create_keyed_shaft),
        ("filleted_plate", create_filleted_plate)
    ]


# ---------------------------------------------------------------------------
# Evaluation helper functions (volumetric IoU + Chamfer distance)
# ---------------------------------------------------------------------------
def sample_point_cloud(part, num_points=1024):
    """Sample point cloud from a 3D part for IoU and Chamfer distance calculations.
    Uses a simple random sampling of vertices from the part's faces and edges.
    """
    try:
        from OCP.TopoDS import TopExp, TopoDS_Vertex
        from OCP.gp import gp_Pnt
        
        points = []
        shape = part.wrapped if hasattr(part, "wrapped") else part
        
        explorer = TopExp(shape, TopExp.TopAbs_VERTEX)
        vertex_count = 0
        vertices = []
        while explorer.More():
            v = TopoDS_Vertex_s(explorer.Current())
            p = gp_Pnt()
            v.Degenerated()
            v.PCoordinates(p)
            vertices.append((p.X(), p.Y(), p.Z()))
            explorer.Next()
        
        if vertices:
            import random
            sampled = random.sample(vertices, min(num_points, len(vertices)))
            return np.array(sampled)
            
    except Exception:
        pass
    
    # Fallback: use build123d's vertex sampling
    pts = []
    for v in part.vertices():
        pts.append([v.X, v.Y, v.Z])
        if len(pts) >= num_points:
            break
    
    if not pts:
        return np.zeros((0, 3))
    return np.array(pts)


def compute_volumetric_iou(part1, part2, resolution=0.1):
    """Compute volumetric Intersection over Union between two parts.
    Simple bounding-box voxelization approach - approximate but fast.
    """
    try:
        from OCP.Bnd import Bnd_Box
        from OCP.BRepBndLib import BRepBndLib
        
        box1 = Bnd_Box()
        box2 = Bnd_Box()
        shape1 = part1.wrapped if hasattr(part1, "wrapped") else part1
        shape2 = part2.wrapped if hasattr(part2, "wrapped") else part2
        
        BRepBndLib.Add_s(shape1, box1)
        BRepBndLib.Add_s(shape2, box2)
        
        # Compute bounding box extents
        x1_min, y1_min, z1_min, x1_max, y1_max, z1_max = box1.Get()
        x2_min, y2_min, z2_min, x2_max, y2_max, z2_max = box2.Get()
        
        # Find bounding box that contains both parts
        x_min = min(x1_min, x2_min)
        y_min = min(y1_min, y2_min)
        z_min = min(z1_min, z2_min)
        x_max = max(x1_max, x2_max)
        y_max = max(y1_max, y2_max)
        z_max = max(z1_max, z2_max)
        
        # Calculate dimensions and voxel counts
        dx = x_max - x_min
        dy = y_max - y_min
        dz = z_max - z_min
        
        if dx <= 0 or dy <= 0 or dz <= 0:
            return 0.0
        
        # Create voxel grids
        nx = max(1, int(dx / resolution))
        ny = max(1, int(dy / resolution))
        nz = max(1, int(dz / resolution))
        
        # Initialize voxel grids (empty occupancy)
        grid1 = np.zeros((nx, ny, nz), dtype=bool)
        grid2 = np.zeros((nx, ny, nz), dtype=bool)
        
        # Simple sampling approach: sample from point clouds
        # In a production system, you'd use actual voxelization from OpenCASCADE
        points1 = sample_point_cloud(part1, nx * ny * nz // 2)
        points2 = sample_point_cloud(part2, nx * ny * nz // 2)
        
        # Compute voxel occupancy from sampled points
        if len(points1) > 0:
            for p in points1:
                ix = int((p[0] - x_min) / dx * nx)
                iy = int((p[1] - y_min) / dy * ny)
                iz = int((p[2] - z_min) / dz * nz)
                if 0 <= ix < nx and 0 <= iy < ny and 0 <= iz < nz:
                    grid1[ix, iy, iz] = True
        
        if len(points2) > 0:
            for p in points2:
                ix = int((p[0] - x_min) / dx * nx)
                iy = int((p[1] - y_min) / dy * ny)
                iz = int((p[2] - z_min) / dz * nz)
                if 0 <= ix < nx and 0 <= iy < ny and 0 <= iz < nz:
                    grid2[ix, iy, iz] = True
        
        # Compute intersection and union
        intersection = np.logical_and(grid1, grid2)
        union = np.logical_or(grid1, grid2)
        
        if union.sum() == 0:
            return 0.0
        
        return intersection.sum() / union.sum()
    
    except Exception:
        # Fallback: return 0.0 for approximate calculation
        return 0.0


def compute_chamfer_distance(part1, part2, num_points=1024):
    """Compute Chamfer distance between two parts' point clouds.
    Average distance from each point to the nearest point in the other shape.
    """
    points1 = sample_point_cloud(part1, num_points)
    points2 = sample_point_cloud(part2, num_points)
    
    if len(points1) == 0 or len(points2) == 0:
        return float('inf')
    
    def pairwise_distances(pts1, pts2):
        dists = []
        for p1 in pts1:
            min_dist = float('inf')
            for p2 in pts2:
                d = np.sqrt((p1[0] - p2[0])**2 + (p1[1] - p2[1])**2 + (p1[2] - p2[2])**2)
                min_dist = min(min_dist, d)
            dists.append(min_dist)
        return np.array(dists)
    
    dist1_to_2 = pairwise_distances(points1, points2)
    dist2_to_1 = pairwise_distances(points2, points1)
    
    chamfer_dist = (dist1_to_2.mean() + dist2_to_1.mean()) / 2.0
    return chamfer_dist
