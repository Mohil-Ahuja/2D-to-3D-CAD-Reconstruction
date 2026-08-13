# Parametric Part Templates — Procedural CAD generator for training data.
#
# Each template function:
#   - Accepts randomized numeric parameters
#   - Builds a part using build123d
#   - Returns (Part, op_sequence_list)
#
# Parameters are sampled from specified ranges by the generator.

import math
import random
from build123d import ( extrude,
    Align, Axis, Box, BuildPart, BuildSketch, Circle, Cylinder,
    GridLocations, Locations, Mode, PolarLocations, Rectangle,
    chamfer, fillet, Plane,
)


# ---------------------------------------------------------------------------
# 1. Block with through-holes
# ---------------------------------------------------------------------------
def block_holes(length=30.0, width=20.0, height=10.0,
                hole_positions=None, hole_radius=2.0):
    """Rectangular block with N through-holes on the top face."""
    if hole_positions is None:
        hole_positions = [(0.0, 0.0)]

    with BuildPart() as part:
        Box(length, width, height)
        top_face = part.faces().sort_by(Axis.Z)[-1]
        with BuildSketch(top_face):
            for hx, hy in hole_positions:
                with Locations((hx, hy)):
                    Circle(hole_radius)
        extrude(amount=-height, mode=Mode.SUBTRACT)

    ops = [
        {"type": "new_sketch", "plane": "XY", "origin": [0, 0, -height / 2]},
        {"type": "rect", "cx": 0.0, "cy": 0.0, "w": length, "h": width},
        {"type": "end_sketch"},
        {"type": "extrude", "distance": height, "direction": "up"},
    ]
    # Sketch for holes
    ops.append({"type": "new_sketch", "plane": "XY", "origin": [0, 0, height / 2]})
    for hx, hy in hole_positions:
        ops.append({"type": "circle", "cx": hx, "cy": hy, "r": hole_radius})
    ops.append({"type": "end_sketch"})
    ops.append({"type": "cut", "distance": height, "direction": "down"})

    return part.part, ops


BLOCK_HOLES_RANGES = {
    "length": (15.0, 50.0),
    "width": (10.0, 40.0),
    "height": (5.0, 25.0),
    "hole_radius": (1.5, 5.0),
    "n_holes": (1, 4),
}


def sample_block_holes(rng: random.Random):
    r = BLOCK_HOLES_RANGES
    l = rng.uniform(*r["length"])
    w = rng.uniform(*r["width"])
    h = rng.uniform(*r["height"])
    hr = rng.uniform(*r["hole_radius"])
    n = rng.randint(*r["n_holes"])
    # Place holes within the face, leaving margin
    margin = hr + 2.0
    positions = []
    for _ in range(n):
        hx = rng.uniform(-l / 2 + margin, l / 2 - margin)
        hy = rng.uniform(-w / 2 + margin, w / 2 - margin)
        positions.append((round(hx, 1), round(hy, 1)))
    return block_holes(round(l, 1), round(w, 1), round(h, 1), positions, round(hr, 1))


# ---------------------------------------------------------------------------
# 2. L-bracket
# ---------------------------------------------------------------------------
def l_bracket(arm1_len=30.0, arm2_len=40.0, arm_width=10.0,
              thickness=10.0, hole_positions=None, hole_radius=2.0):
    """L-shaped profile extruded to thickness, with optional holes."""
    with BuildPart() as part:
        with BuildSketch() as _sk:
            Rectangle(arm1_len, arm_width, align=(Align.MIN, Align.MIN))
            Rectangle(arm_width, arm2_len, align=(Align.MIN, Align.MIN))
        extrude(amount=thickness)
        if hole_positions:
            with BuildSketch(Plane.XY.offset(thickness)):
                for hx, hy in hole_positions:
                    with Locations((hx, hy)):
                        Circle(hole_radius)
            extrude(amount=-thickness, mode=Mode.SUBTRACT)

    ops = [
        {"type": "new_sketch", "plane": "XY", "origin": [0, 0, 0]},
        {"type": "rect", "cx": arm1_len / 2, "cy": arm_width / 2,
         "w": arm1_len, "h": arm_width},
        {"type": "rect", "cx": arm_width / 2, "cy": arm2_len / 2,
         "w": arm_width, "h": arm2_len},
        {"type": "end_sketch"},
        {"type": "extrude", "distance": thickness, "direction": "up"},
    ]
    if hole_positions:
        ops.append({"type": "new_sketch", "plane": "XY",
                     "origin": [0, 0, thickness]})
        for hx, hy in hole_positions:
            ops.append({"type": "circle", "cx": hx, "cy": hy, "r": hole_radius})
        ops.append({"type": "end_sketch"})
        ops.append({"type": "cut", "distance": thickness, "direction": "down"})

    return part.part, ops


L_BRACKET_RANGES = {
    "arm1_len": (20.0, 50.0),
    "arm2_len": (25.0, 60.0),
    "arm_width": (6.0, 15.0),
    "thickness": (5.0, 15.0),
    "hole_radius": (1.5, 4.0),
}


def sample_l_bracket(rng: random.Random):
    r = L_BRACKET_RANGES
    a1 = round(rng.uniform(*r["arm1_len"]), 1)
    a2 = round(rng.uniform(*r["arm2_len"]), 1)
    aw = round(rng.uniform(*r["arm_width"]), 1)
    t  = round(rng.uniform(*r["thickness"]), 1)
    hr = round(rng.uniform(*r["hole_radius"]), 1)
    # Optionally add 1-2 holes in the horizontal arm
    n_holes = rng.randint(0, 2)
    positions = []
    margin = hr + 2.0
    for _ in range(n_holes):
        hx = rng.uniform(aw + margin, a1 - margin) if a1 > aw + 2 * margin else a1 / 2
        hy = rng.uniform(margin, aw - margin) if aw > 2 * margin else aw / 2
        positions.append((round(hx, 1), round(hy, 1)))
    return l_bracket(a1, a2, aw, t, positions if positions else None, hr)


# ---------------------------------------------------------------------------
# 3. U-channel
# ---------------------------------------------------------------------------
def u_channel(web_height=30.0, flange_width=15.0, wall_thickness=5.0,
              channel_length=40.0):
    """U-shaped (channel) cross-section extruded along Z."""
    total_width = flange_width * 2 + wall_thickness
    with BuildPart() as part:
        # Outer rectangle (centered at origin for sketch-plane coordinate range)
        with BuildSketch(Plane.XY.offset(-channel_length / 2)) as _sk:
            Rectangle(total_width, web_height, align=(Align.MIN, Align.MIN))
            # Subtract inner pocket
            with Locations((wall_thickness + (total_width - 2 * wall_thickness) / 2,
                            wall_thickness + (web_height - wall_thickness) / 2)):
                Rectangle(total_width - 2 * wall_thickness,
                          web_height - wall_thickness, mode=Mode.SUBTRACT)
        extrude(amount=channel_length)

    inner_w = total_width - 2 * wall_thickness
    inner_h = web_height - wall_thickness
    ops = [
        {"type": "new_sketch", "plane": "XY", "origin": [0, 0, -channel_length / 2]},
        {"type": "rect", "cx": total_width / 2, "cy": web_height / 2,
         "w": total_width, "h": web_height},
        {"type": "end_sketch"},
        {"type": "extrude", "distance": channel_length, "direction": "up"},
        {"type": "new_sketch", "plane": "XY",
         "origin": [0, 0, channel_length / 2]},
        {"type": "rect", "cx": wall_thickness + inner_w / 2,
         "cy": wall_thickness + inner_h / 2,
         "w": inner_w, "h": inner_h},
        {"type": "end_sketch"},
        {"type": "cut", "distance": channel_length, "direction": "down"},
    ]
    return part.part, ops


U_CHANNEL_RANGES = {
    "web_height": (20.0, 50.0),
    "flange_width": (8.0, 25.0),
    "wall_thickness": (3.0, 8.0),
    "channel_length": (30.0, 80.0),
}


def sample_u_channel(rng: random.Random):
    r = U_CHANNEL_RANGES
    return u_channel(
        web_height=round(rng.uniform(*r["web_height"]), 1),
        flange_width=round(rng.uniform(*r["flange_width"]), 1),
        wall_thickness=round(rng.uniform(*r["wall_thickness"]), 1),
        channel_length=round(rng.uniform(*r["channel_length"]), 1),
    )


# ---------------------------------------------------------------------------
# 4. Flange plate (circular with bolt holes)
# ---------------------------------------------------------------------------
def flange_plate(outer_radius=25.0, thickness=5.0, center_hole_radius=5.0,
                 bolt_circle_radius=18.0, bolt_count=6, bolt_hole_radius=2.0):
    """Circular plate with center hole and bolt-circle pattern."""
    with BuildPart() as part:
        Cylinder(radius=outer_radius, height=thickness)
        top = part.faces().sort_by(Axis.Z)[-1]
        with BuildSketch(top):
            with PolarLocations(radius=bolt_circle_radius, count=bolt_count):
                Circle(bolt_hole_radius)
            Circle(center_hole_radius)
        extrude(amount=-thickness, mode=Mode.SUBTRACT)

    ops = [
        {"type": "new_sketch", "plane": "XY", "origin": [0, 0, -thickness / 2]},
        {"type": "circle", "cx": 0, "cy": 0, "r": outer_radius},
        {"type": "end_sketch"},
        {"type": "extrude", "distance": thickness, "direction": "up"},
        {"type": "new_sketch", "plane": "XY", "origin": [0, 0, thickness / 2]},
        {"type": "polar_pattern", "count": bolt_count, "axis": "Z",
         "center": [0, 0, 0], "radius": bolt_circle_radius,
         "shape": "circle", "r": bolt_hole_radius},
        {"type": "circle", "cx": 0, "cy": 0, "r": center_hole_radius},
        {"type": "end_sketch"},
        {"type": "cut", "distance": thickness, "direction": "down"},
    ]
    return part.part, ops


FLANGE_PLATE_RANGES = {
    "outer_radius": (15.0, 40.0),
    "thickness": (3.0, 10.0),
    "center_hole_radius": (3.0, 10.0),
    "bolt_circle_radius": (10.0, 30.0),
    "bolt_count": (3, 8),
    "bolt_hole_radius": (1.5, 4.0),
}


def sample_flange_plate(rng: random.Random):
    r = FLANGE_PLATE_RANGES
    outer_r = round(rng.uniform(*r["outer_radius"]), 1)
    center_r = round(rng.uniform(r["center_hole_radius"][0],
                                  min(r["center_hole_radius"][1], outer_r * 0.3)), 1)
    bolt_r = round(rng.uniform(center_r + 3, outer_r - 3), 1)
    bolt_hr = round(rng.uniform(*r["bolt_hole_radius"]), 1)
    return flange_plate(
        outer_radius=outer_r,
        thickness=round(rng.uniform(*r["thickness"]), 1),
        center_hole_radius=center_r,
        bolt_circle_radius=bolt_r,
        bolt_count=rng.randint(*r["bolt_count"]),
        bolt_hole_radius=min(bolt_hr, (bolt_r * math.sin(math.pi / 8)) - 0.5),
    )


# ---------------------------------------------------------------------------
# 5. Stepped shaft (multi-diameter)
# ---------------------------------------------------------------------------
def stepped_shaft(segments=None):
    """Multi-step cylindrical shaft. segments = [(radius, length), ...]"""
    if segments is None:
        segments = [(10, 20), (7, 15), (5, 10)]

    total_length = sum(l for _, l in segments)
    start_z = -total_length / 2

    with BuildPart() as part:
        z_offset = start_z
        for i, (r, l) in enumerate(segments):
            with BuildSketch(Plane.XY.offset(z_offset)):
                Circle(r)
            extrude(amount=l)
            z_offset += l

    ops = []
    z = start_z
    for r, l in segments:
        ops.append({"type": "new_sketch", "plane": "XY", "origin": [0, 0, z]})
        ops.append({"type": "circle", "cx": 0, "cy": 0, "r": r})
        ops.append({"type": "end_sketch"})
        ops.append({"type": "extrude", "distance": l, "direction": "up"})
        z += l

    return part.part, ops


STEPPED_SHAFT_RANGES = {
    "n_segments": (2, 4),
    "radius": (4.0, 15.0),
    "length": (8.0, 30.0),
}


def sample_stepped_shaft(rng: random.Random):
    r = STEPPED_SHAFT_RANGES
    n = rng.randint(*r["n_segments"])
    # Radii should decrease for a typical shaft
    radii = sorted([round(rng.uniform(*r["radius"]), 1) for _ in range(n)],
                   reverse=True)
    lengths = [round(rng.uniform(*r["length"]), 1) for _ in range(n)]
    # Keep total length within COORD_RANGE (+/-50 from centered origin)
    if sum(lengths) > 96.0:
        scale = 96.0 / sum(lengths)
        lengths = [round(l * scale, 1) for l in lengths]
    return stepped_shaft(list(zip(radii, lengths)))


# ---------------------------------------------------------------------------
# 6. Pocket block (rectangular pockets)
# ---------------------------------------------------------------------------
def pocket_block(length=40.0, width=30.0, height=15.0,
                 pocket_x=0.0, pocket_y=0.0,
                 pocket_w=20.0, pocket_h=15.0, pocket_depth=8.0):
    """Block with a rectangular pocket on top."""
    with BuildPart() as part:
        Box(length, width, height)
        top = part.faces().sort_by(Axis.Z)[-1]
        with BuildSketch(top):
            with Locations((pocket_x, pocket_y)):
                Rectangle(pocket_w, pocket_h)
        extrude(amount=-pocket_depth, mode=Mode.SUBTRACT)

    ops = [
        {"type": "new_sketch", "plane": "XY", "origin": [0, 0, -height / 2]},
        {"type": "rect", "cx": 0, "cy": 0, "w": length, "h": width},
        {"type": "end_sketch"},
        {"type": "extrude", "distance": height, "direction": "up"},
        {"type": "new_sketch", "plane": "XY", "origin": [0, 0, height / 2]},
        {"type": "rect", "cx": pocket_x, "cy": pocket_y,
         "w": pocket_w, "h": pocket_h},
        {"type": "end_sketch"},
        {"type": "cut", "distance": pocket_depth, "direction": "down"},
    ]
    return part.part, ops


POCKET_BLOCK_RANGES = {
    "length": (25.0, 50.0),
    "width": (20.0, 40.0),
    "height": (10.0, 25.0),
    "pocket_w": (10.0, 30.0),
    "pocket_h": (8.0, 25.0),
    "pocket_depth": (3.0, 15.0),
}


def sample_pocket_block(rng: random.Random):
    r = POCKET_BLOCK_RANGES
    l = round(rng.uniform(*r["length"]), 1)
    w = round(rng.uniform(*r["width"]), 1)
    h = round(rng.uniform(*r["height"]), 1)
    pw = round(rng.uniform(r["pocket_w"][0], min(r["pocket_w"][1], l - 4)), 1)
    ph = round(rng.uniform(r["pocket_h"][0], min(r["pocket_h"][1], w - 4)), 1)
    pd = round(rng.uniform(r["pocket_depth"][0], min(r["pocket_depth"][1], h - 2)), 1)
    px = round(rng.uniform(-(l - pw) / 2 + 1, (l - pw) / 2 - 1), 1)
    py = round(rng.uniform(-(w - ph) / 2 + 1, (w - ph) / 2 - 1), 1)
    return pocket_block(l, w, h, px, py, pw, ph, pd)


# ---------------------------------------------------------------------------
# 7. Filleted bracket (block with edge fillets)
# ---------------------------------------------------------------------------
def filleted_bracket(length=40.0, width=30.0, height=15.0,
                     fillet_radius=4.0, hole_positions=None, hole_radius=2.5):
    """Rectangular block with filleted vertical edges and optional holes."""
    with BuildPart() as part:
        Box(length, width, height)
        z_edges = part.edges().filter_by(Axis.Z)
        fillet(z_edges, radius=fillet_radius)
        if hole_positions:
            top = part.faces().sort_by(Axis.Z)[-1]
            with BuildSketch(top):
                for hx, hy in hole_positions:
                    with Locations((hx, hy)):
                        Circle(hole_radius)
            extrude(amount=-height, mode=Mode.SUBTRACT)

    ops = [
        {"type": "new_sketch", "plane": "XY", "origin": [0, 0, -height / 2]},
        {"type": "rect", "cx": 0, "cy": 0, "w": length, "h": width},
        {"type": "end_sketch"},
        {"type": "extrude", "distance": height, "direction": "up"},
        {"type": "fillet", "radius": fillet_radius, "edge_selector": "Z_axes"},
    ]
    if hole_positions:
        ops.append({"type": "new_sketch", "plane": "XY",
                     "origin": [0, 0, height / 2]})
        for hx, hy in hole_positions:
            ops.append({"type": "circle", "cx": hx, "cy": hy, "r": hole_radius})
        ops.append({"type": "end_sketch"})
        ops.append({"type": "cut", "distance": height, "direction": "down"})

    return part.part, ops


FILLETED_BRACKET_RANGES = {
    "length": (25.0, 50.0),
    "width": (20.0, 40.0),
    "height": (8.0, 20.0),
    "fillet_radius": (2.0, 8.0),
    "hole_radius": (1.5, 4.0),
}


def sample_filleted_bracket(rng: random.Random):
    r = FILLETED_BRACKET_RANGES
    l = round(rng.uniform(*r["length"]), 1)
    w = round(rng.uniform(*r["width"]), 1)
    h = round(rng.uniform(*r["height"]), 1)
    fr = round(rng.uniform(r["fillet_radius"][0],
                            min(r["fillet_radius"][1], min(l, w) / 2 - 1)), 1)
    hr = round(rng.uniform(*r["hole_radius"]), 1)
    # 2x2 grid of holes
    n = rng.randint(0, 4)
    positions = []
    margin = hr + fr + 1
    for _ in range(n):
        hx = rng.uniform(-l / 2 + margin, l / 2 - margin)
        hy = rng.uniform(-w / 2 + margin, w / 2 - margin)
        positions.append((round(hx, 1), round(hy, 1)))
    return filleted_bracket(l, w, h, fr, positions if positions else None, hr)


# ---------------------------------------------------------------------------
# 8. Slotted plate
# ---------------------------------------------------------------------------
def slotted_plate(length=50.0, width=30.0, thickness=5.0,
                  slot_x=0.0, slot_y=0.0,
                  slot_length=20.0, slot_width=6.0):
    """Flat plate with an elongated slot (stadium shape via rect + two semicircles)."""
    slot_r = slot_width / 2
    with BuildPart() as part:
        Box(length, width, thickness)
        top = part.faces().sort_by(Axis.Z)[-1]
        with BuildSketch(top):
            with Locations((slot_x, slot_y)):
                # Slot = rectangle + semicircles at ends
                Rectangle(slot_length - slot_width, slot_width)
                with Locations(((slot_length - slot_width) / 2, 0)):
                    Circle(slot_r)
                with Locations((-(slot_length - slot_width) / 2, 0)):
                    Circle(slot_r)
        extrude(amount=-thickness, mode=Mode.SUBTRACT)

    ops = [
        {"type": "new_sketch", "plane": "XY", "origin": [0, 0, -thickness / 2]},
        {"type": "rect", "cx": 0, "cy": 0, "w": length, "h": width},
        {"type": "end_sketch"},
        {"type": "extrude", "distance": thickness, "direction": "up"},
        {"type": "new_sketch", "plane": "XY", "origin": [0, 0, thickness / 2]},
        {"type": "rect", "cx": slot_x, "cy": slot_y,
         "w": slot_length - slot_width, "h": slot_width},
        {"type": "circle", "cx": slot_x + (slot_length - slot_width) / 2,
         "cy": slot_y, "r": slot_r},
        {"type": "circle", "cx": slot_x - (slot_length - slot_width) / 2,
         "cy": slot_y, "r": slot_r},
        {"type": "end_sketch"},
        {"type": "cut", "distance": thickness, "direction": "down"},
    ]
    return part.part, ops


SLOTTED_PLATE_RANGES = {
    "length": (30.0, 60.0),
    "width": (20.0, 40.0),
    "thickness": (3.0, 10.0),
    "slot_length": (15.0, 35.0),
    "slot_width": (4.0, 10.0),
}


def sample_slotted_plate(rng: random.Random):
    r = SLOTTED_PLATE_RANGES
    l = round(rng.uniform(*r["length"]), 1)
    w = round(rng.uniform(*r["width"]), 1)
    t = round(rng.uniform(*r["thickness"]), 1)
    sl = round(rng.uniform(r["slot_length"][0], min(r["slot_length"][1], l - 6)), 1)
    sw = round(rng.uniform(r["slot_width"][0], min(r["slot_width"][1], w - 6)), 1)
    sx = round(rng.uniform(-(l - sl) / 2 + 1, (l - sl) / 2 - 1), 1)
    sy = round(rng.uniform(-(w - sw) / 2 + 1, (w - sw) / 2 - 1), 1)
    return slotted_plate(l, w, t, sx, sy, sl, sw)


# ---------------------------------------------------------------------------
# 9. Boss plate (plate with cylindrical bosses)
# ---------------------------------------------------------------------------
def boss_plate(length=40.0, width=30.0, base_thickness=5.0,
               boss_positions=None, boss_radius=5.0, boss_height=8.0):
    """Flat plate with cylindrical bosses on top."""
    if boss_positions is None:
        boss_positions = [(0.0, 0.0)]

    with BuildPart() as part:
        Box(length, width, base_thickness)
        top = part.faces().sort_by(Axis.Z)[-1]
        for bx, by in boss_positions:
            with BuildSketch(top):
                with Locations((bx, by)):
                    Circle(boss_radius)
            extrude(amount=boss_height)

    ops = [
        {"type": "new_sketch", "plane": "XY", "origin": [0, 0, -base_thickness / 2]},
        {"type": "rect", "cx": 0, "cy": 0, "w": length, "h": width},
        {"type": "end_sketch"},
        {"type": "extrude", "distance": base_thickness, "direction": "up"},
    ]
    for bx, by in boss_positions:
        ops.append({"type": "new_sketch", "plane": "XY",
                     "origin": [0, 0, base_thickness / 2]})
        ops.append({"type": "circle", "cx": bx, "cy": by, "r": boss_radius})
        ops.append({"type": "end_sketch"})
        ops.append({"type": "extrude", "distance": boss_height, "direction": "up"})

    return part.part, ops


BOSS_PLATE_RANGES = {
    "length": (30.0, 60.0),
    "width": (20.0, 40.0),
    "base_thickness": (3.0, 8.0),
    "boss_radius": (3.0, 8.0),
    "boss_height": (5.0, 15.0),
    "n_bosses": (1, 4),
}


def sample_boss_plate(rng: random.Random):
    r = BOSS_PLATE_RANGES
    l = round(rng.uniform(*r["length"]), 1)
    w = round(rng.uniform(*r["width"]), 1)
    bt = round(rng.uniform(*r["base_thickness"]), 1)
    br = round(rng.uniform(*r["boss_radius"]), 1)
    bh = round(rng.uniform(*r["boss_height"]), 1)
    n = rng.randint(*r["n_bosses"])
    margin = br + 2
    positions = []
    for _ in range(n):
        bx = rng.uniform(-l / 2 + margin, l / 2 - margin)
        by = rng.uniform(-w / 2 + margin, w / 2 - margin)
        positions.append((round(bx, 1), round(by, 1)))
    return boss_plate(l, w, bt, positions, br, bh)


# ---------------------------------------------------------------------------
# 10. Chamfered block
# ---------------------------------------------------------------------------
def chamfered_block(length=35.0, width=25.0, height=12.0,
                    chamfer_dist=3.0):
    """Block with chamfered vertical edges."""
    with BuildPart() as part:
        Box(length, width, height)
        z_edges = part.edges().filter_by(Axis.Z)
        chamfer(z_edges, length=chamfer_dist)

    ops = [
        {"type": "new_sketch", "plane": "XY", "origin": [0, 0, -height / 2]},
        {"type": "rect", "cx": 0, "cy": 0, "w": length, "h": width},
        {"type": "end_sketch"},
        {"type": "extrude", "distance": height, "direction": "up"},
        {"type": "chamfer", "distance": chamfer_dist, "edge_selector": "Z_axes"},
    ]
    return part.part, ops


CHAMFERED_BLOCK_RANGES = {
    "length": (20.0, 50.0),
    "width": (15.0, 40.0),
    "height": (8.0, 25.0),
    "chamfer_dist": (1.5, 6.0),
}


def sample_chamfered_block(rng: random.Random):
    r = CHAMFERED_BLOCK_RANGES
    l = round(rng.uniform(*r["length"]), 1)
    w = round(rng.uniform(*r["width"]), 1)
    h = round(rng.uniform(*r["height"]), 1)
    cd = round(rng.uniform(r["chamfer_dist"][0],
                            min(r["chamfer_dist"][1], min(l, w) / 2 - 1)), 1)
    return chamfered_block(l, w, h, cd)


# ---------------------------------------------------------------------------
# Template registry
# ---------------------------------------------------------------------------
TEMPLATES = {
    "block_holes":       sample_block_holes,
    "l_bracket":         sample_l_bracket,
    "u_channel":         sample_u_channel,
    "flange_plate":      sample_flange_plate,
    "stepped_shaft":     sample_stepped_shaft,
    "pocket_block":      sample_pocket_block,
    "filleted_bracket":  sample_filleted_bracket,
    "slotted_plate":     sample_slotted_plate,
    "boss_plate":        sample_boss_plate,
    "chamfered_block":   sample_chamfered_block,
}


def sample_random_part(rng: random.Random = None):
    """Pick a random template and generate a part with random parameters."""
    if rng is None:
        rng = random.Random()
    template_name = rng.choice(list(TEMPLATES.keys()))
    part, ops = TEMPLATES[template_name](rng)
    return template_name, part, ops
