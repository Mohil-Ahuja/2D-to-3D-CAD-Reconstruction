# Op Vocabulary — DeepCAD-style operation schema for CAD construction sequences.
#
# Each CAD model is represented as an ordered list of operations.
# Continuous parameters are quantized to N_BINS discrete values for the ML model.

import json
from dataclasses import dataclass, field, asdict
from typing import List, Optional, Dict, Any

# ---------------------------------------------------------------------------
# Quantisation
# ---------------------------------------------------------------------------
N_BINS = 256          # Number of quantization bins (per DeepCAD)
COORD_RANGE = (-50.0, 50.0)   # mm — covers our part size range
DIST_RANGE  = (0.0, 100.0)    # mm — positive distances
ANGLE_RANGE = (0.0, 360.0)    # degrees

def quantize(value: float, lo: float, hi: float, n_bins: int = N_BINS) -> int:
    """Map a continuous value to a discrete bin index in [0, n_bins-1]."""
    clamped = max(lo, min(hi, value))
    normalized = (clamped - lo) / (hi - lo)
    return min(int(normalized * n_bins), n_bins - 1)

def dequantize(bin_idx: int, lo: float, hi: float, n_bins: int = N_BINS) -> float:
    """Map a bin index back to a continuous value (bin center)."""
    return lo + (bin_idx + 0.5) * (hi - lo) / n_bins

# ---------------------------------------------------------------------------
# Op-type enumeration
# ---------------------------------------------------------------------------
OP_TYPES = [
    "new_sketch",     # Start a new 2D sketch on a plane
    "end_sketch",     # Finish the current sketch
    "rect",           # Rectangle in sketch: cx, cy, w, h
    "circle",         # Circle in sketch: cx, cy, r
    "line",           # Line segment: x1, y1, x2, y2
    "arc",            # Arc: cx, cy, r, start_angle, end_angle
    "extrude",        # Extrude sketch: distance, direction
    "cut",            # Cut (subtractive extrude): distance, direction
    "fillet",         # Fillet edges: radius, edge_selector
    "chamfer",        # Chamfer edges: distance, edge_selector
    "polar_pattern",  # Polar array: count, radius, shape params
    "rect_pattern",   # Rectangular array: dx, dy, nx, ny, shape params
]

PLANES = ["XY", "XZ", "YZ"]
DIRECTIONS = ["up", "down"]
EDGE_SELECTORS = ["Z_axes", "X_axes", "Y_axes", "all"]

# Special tokens for sequence model
SPECIAL_TOKENS = {
    "PAD": 0,
    "SOS": 1,  # Start of sequence
    "EOS": 2,  # End of sequence
}

# ---------------------------------------------------------------------------
# Token encoding — flatten each op into a fixed set of token slots
# ---------------------------------------------------------------------------
# Each op is encoded as: [op_type_token, param1, param2, ..., paramK]
# We use a fixed max of 8 param slots per op (pad unused with 0).
MAX_PARAMS_PER_OP = 8

def _op_type_offset():
    """Token IDs for op types start after special tokens."""
    return len(SPECIAL_TOKENS)

def op_type_to_token(op_type: str) -> int:
    return _op_type_offset() + OP_TYPES.index(op_type)

def token_to_op_type(token: int) -> str:
    idx = token - _op_type_offset()
    if 0 <= idx < len(OP_TYPES):
        return OP_TYPES[idx]
    raise ValueError(f"Invalid op type token: {token}")

# Parameter tokens occupy a separate range after op-type tokens
PARAM_TOKEN_OFFSET = _op_type_offset() + len(OP_TYPES)
VOCAB_SIZE = PARAM_TOKEN_OFFSET + N_BINS  # total vocabulary size

def param_to_token(value: float, lo: float, hi: float) -> int:
    """Quantize a float parameter and return its token ID."""
    return PARAM_TOKEN_OFFSET + quantize(value, lo, hi)

def token_to_param(token: int, lo: float, hi: float) -> float:
    """Dequantize a token ID back to a float parameter."""
    bin_idx = token - PARAM_TOKEN_OFFSET
    return dequantize(bin_idx, lo, hi)

# ---------------------------------------------------------------------------
# Op → token sequence conversion
# ---------------------------------------------------------------------------

def encode_op(op: dict) -> List[int]:
    """
    Encode a single op dict into a list of tokens.
    Returns: [op_type_token, param1_token, param2_token, ...]
    Unused param slots are filled with PAD.
    """
    op_type = op["type"]
    tokens = [op_type_to_token(op_type)]
    
    if op_type == "new_sketch":
        plane_idx = PLANES.index(op.get("plane", "XY"))
        origin = op.get("origin", [0, 0, 0])
        tokens.append(PARAM_TOKEN_OFFSET + plane_idx)  # plane as small index
        tokens.append(param_to_token(origin[0], *COORD_RANGE))
        tokens.append(param_to_token(origin[1], *COORD_RANGE))
        tokens.append(param_to_token(origin[2], *COORD_RANGE))

    elif op_type == "end_sketch":
        pass  # No parameters

    elif op_type == "rect":
        tokens.append(param_to_token(op["cx"], *COORD_RANGE))
        tokens.append(param_to_token(op["cy"], *COORD_RANGE))
        tokens.append(param_to_token(op["w"], *DIST_RANGE))
        tokens.append(param_to_token(op["h"], *DIST_RANGE))

    elif op_type == "circle":
        tokens.append(param_to_token(op["cx"], *COORD_RANGE))
        tokens.append(param_to_token(op["cy"], *COORD_RANGE))
        tokens.append(param_to_token(op["r"], *DIST_RANGE))

    elif op_type == "line":
        tokens.append(param_to_token(op["x1"], *COORD_RANGE))
        tokens.append(param_to_token(op["y1"], *COORD_RANGE))
        tokens.append(param_to_token(op["x2"], *COORD_RANGE))
        tokens.append(param_to_token(op["y2"], *COORD_RANGE))

    elif op_type == "arc":
        tokens.append(param_to_token(op["cx"], *COORD_RANGE))
        tokens.append(param_to_token(op["cy"], *COORD_RANGE))
        tokens.append(param_to_token(op["r"], *DIST_RANGE))
        tokens.append(param_to_token(op["start_angle"], *ANGLE_RANGE))
        tokens.append(param_to_token(op["end_angle"], *ANGLE_RANGE))

    elif op_type in ("extrude", "cut"):
        tokens.append(param_to_token(op["distance"], *DIST_RANGE))
        dir_idx = DIRECTIONS.index(op.get("direction", "up"))
        tokens.append(PARAM_TOKEN_OFFSET + dir_idx)

    elif op_type in ("fillet", "chamfer"):
        tokens.append(param_to_token(op["radius"] if op_type == "fillet" 
                                     else op["distance"], *DIST_RANGE))
        sel_idx = EDGE_SELECTORS.index(op.get("edge_selector", "all"))
        tokens.append(PARAM_TOKEN_OFFSET + sel_idx)

    elif op_type == "polar_pattern":
        tokens.append(param_to_token(op["count"], 1, 20))
        tokens.append(param_to_token(op["radius"], *DIST_RANGE))
        tokens.append(param_to_token(op.get("r", 2.0), *DIST_RANGE))

    elif op_type == "rect_pattern":
        tokens.append(param_to_token(op["dx"], *DIST_RANGE))
        tokens.append(param_to_token(op["dy"], *DIST_RANGE))
        tokens.append(param_to_token(op["nx"], 1, 10))
        tokens.append(param_to_token(op["ny"], 1, 10))
        tokens.append(param_to_token(op.get("r", 2.0), *DIST_RANGE))

    # Pad to fixed width
    while len(tokens) < 1 + MAX_PARAMS_PER_OP:
        tokens.append(SPECIAL_TOKENS["PAD"])

    return tokens


def encode_sequence(ops: List[dict]) -> List[int]:
    """Encode a full op sequence into a flat token list with SOS/EOS."""
    tokens = [SPECIAL_TOKENS["SOS"]]
    for op in ops:
        tokens.extend(encode_op(op))
    tokens.append(SPECIAL_TOKENS["EOS"])
    return tokens


def decode_op_tokens(tokens: List[int]) -> dict:
    """
    Decode a chunk of (1 + MAX_PARAMS_PER_OP) tokens back into an op dict.
    Inverse of encode_op.
    """
    op_type = token_to_op_type(tokens[0])
    params = tokens[1:]
    op = {"type": op_type}

    if op_type == "new_sketch":
        plane_idx = params[0] - PARAM_TOKEN_OFFSET
        op["plane"] = PLANES[plane_idx] if 0 <= plane_idx < len(PLANES) else "XY"
        op["origin"] = [
            round(token_to_param(params[1], *COORD_RANGE), 2),
            round(token_to_param(params[2], *COORD_RANGE), 2),
            round(token_to_param(params[3], *COORD_RANGE), 2),
        ]

    elif op_type == "rect":
        op["cx"] = round(token_to_param(params[0], *COORD_RANGE), 2)
        op["cy"] = round(token_to_param(params[1], *COORD_RANGE), 2)
        op["w"]  = round(token_to_param(params[2], *DIST_RANGE), 2)
        op["h"]  = round(token_to_param(params[3], *DIST_RANGE), 2)

    elif op_type == "circle":
        op["cx"] = round(token_to_param(params[0], *COORD_RANGE), 2)
        op["cy"] = round(token_to_param(params[1], *COORD_RANGE), 2)
        op["r"]  = round(token_to_param(params[2], *DIST_RANGE), 2)

    elif op_type == "line":
        op["x1"] = round(token_to_param(params[0], *COORD_RANGE), 2)
        op["y1"] = round(token_to_param(params[1], *COORD_RANGE), 2)
        op["x2"] = round(token_to_param(params[2], *COORD_RANGE), 2)
        op["y2"] = round(token_to_param(params[3], *COORD_RANGE), 2)

    elif op_type == "arc":
        op["cx"] = round(token_to_param(params[0], *COORD_RANGE), 2)
        op["cy"] = round(token_to_param(params[1], *COORD_RANGE), 2)
        op["r"]  = round(token_to_param(params[2], *DIST_RANGE), 2)
        op["start_angle"] = round(token_to_param(params[3], *ANGLE_RANGE), 2)
        op["end_angle"]   = round(token_to_param(params[4], *ANGLE_RANGE), 2)

    elif op_type in ("extrude", "cut"):
        op["distance"] = round(token_to_param(params[0], *DIST_RANGE), 2)
        dir_idx = params[1] - PARAM_TOKEN_OFFSET
        op["direction"] = DIRECTIONS[dir_idx] if 0 <= dir_idx < len(DIRECTIONS) else "up"

    elif op_type in ("fillet", "chamfer"):
        key = "radius" if op_type == "fillet" else "distance"
        op[key] = round(token_to_param(params[0], *DIST_RANGE), 2)
        sel_idx = params[1] - PARAM_TOKEN_OFFSET
        op["edge_selector"] = (EDGE_SELECTORS[sel_idx] 
                               if 0 <= sel_idx < len(EDGE_SELECTORS) else "all")

    elif op_type == "polar_pattern":
        op["count"]  = max(1, round(token_to_param(params[0], 1, 20)))
        op["radius"] = round(token_to_param(params[1], *DIST_RANGE), 2)
        op["r"]      = round(token_to_param(params[2], *DIST_RANGE), 2)

    elif op_type == "rect_pattern":
        op["dx"] = round(token_to_param(params[0], *DIST_RANGE), 2)
        op["dy"] = round(token_to_param(params[1], *DIST_RANGE), 2)
        op["nx"] = max(1, round(token_to_param(params[2], 1, 10)))
        op["ny"] = max(1, round(token_to_param(params[3], 1, 10)))
        op["r"]  = round(token_to_param(params[4], *DIST_RANGE), 2)

    return op


def decode_sequence(tokens: List[int]) -> List[dict]:
    """Decode a flat token list back into a list of op dicts."""
    ops = []
    chunk_size = 1 + MAX_PARAMS_PER_OP
    
    # Strip SOS/EOS
    start = 1 if tokens[0] == SPECIAL_TOKENS["SOS"] else 0
    end = len(tokens)
    for i, t in enumerate(tokens):
        if t == SPECIAL_TOKENS["EOS"]:
            end = i
            break
    
    body = tokens[start:end]
    
    for i in range(0, len(body), chunk_size):
        chunk = body[i:i + chunk_size]
        if len(chunk) < chunk_size:
            break
        if chunk[0] == SPECIAL_TOKENS["PAD"]:
            continue
        try:
            op = decode_op_tokens(chunk)
            ops.append(op)
        except (ValueError, IndexError):
            continue  # skip malformed ops

    return ops


# ---------------------------------------------------------------------------
# Sequence grammar
# ---------------------------------------------------------------------------
# How many values each parameter slot can take. Slots past the end of the list
# always hold PAD.
_SLOT_SIZES = {
    "new_sketch": [len(PLANES), N_BINS, N_BINS, N_BINS],
    "end_sketch": [],
    "rect": [N_BINS] * 4,
    "circle": [N_BINS] * 3,
    "line": [N_BINS] * 4,
    "arc": [N_BINS] * 5,
    "extrude": [N_BINS, len(DIRECTIONS)],
    "cut": [N_BINS, len(DIRECTIONS)],
    "fillet": [N_BINS, len(EDGE_SELECTORS)],
    "chamfer": [N_BINS, len(EDGE_SELECTORS)],
    "polar_pattern": [N_BINS] * 3,
    "rect_pattern": [N_BINS] * 5,
}


def allowed_tokens(tokens: List[int]) -> range:
    """Token IDs that can legally follow `tokens`, which starts with SOS.

    The training loss ignores PAD, so the model never learns to emit the PAD
    slots inside an operation. Decoding has to supply them, otherwise every
    token after the first operation is read from the wrong slot.
    """
    body = tokens[1:]
    slot = len(body) % (1 + MAX_PARAMS_PER_OP)
    if slot == 0:
        # EOS sits directly before the op-type tokens.
        first = SPECIAL_TOKENS["EOS"] if body else _op_type_offset()
        return range(first, PARAM_TOKEN_OFFSET)
    sizes = _SLOT_SIZES[token_to_op_type(body[len(body) - slot])]
    if slot > len(sizes):
        return range(SPECIAL_TOKENS["PAD"], SPECIAL_TOKENS["PAD"] + 1)
    return range(PARAM_TOKEN_OFFSET, PARAM_TOKEN_OFFSET + sizes[slot - 1])
