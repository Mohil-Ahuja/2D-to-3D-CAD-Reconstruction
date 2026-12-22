from build123d import *
from build123d import Line as Build123dLine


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
