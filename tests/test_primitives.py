import json
import os
import sys

# Add the project root to the path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from drawing2part.cad_kernel.primitives import get_all_primitives
from drawing2part.cad_kernel.step_export import export_part, shape_info, validate_watertight


def test_primitives_export_and_validity():
    """Phase 0: Generate 5 parts, export STEP, verify watertight + positive volume."""
    out_dir = os.path.join(os.path.dirname(__file__), "..", "data", "parts")
    seq_dir = os.path.join(os.path.dirname(__file__), "..", "data", "sequences")
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(seq_dir, exist_ok=True)

    primitives = get_all_primitives()
    results = []

    for name, factory_fn in primitives:
        part, seq = factory_fn()
        assert part is not None, f"Failed to generate part {name}"

        # Export STEP
        path = os.path.join(out_dir, f"{name}.step")
        success = export_part(part, path)
        assert success, f"Failed to export STEP for {name}"
        assert os.path.exists(path), f"File {path} does not exist"

        # Validate watertight
        is_valid, msg = validate_watertight(path)
        assert is_valid, f"Part {name} failed watertight validation: {msg}"

        # Geometry info — volume must be positive
        info = shape_info(part)
        assert info["volume"] > 0, f"Part {name} has non-positive volume: {info['volume']}"
        assert info["num_faces"] > 0, f"Part {name} has no faces"

        # Save op sequence
        seq_path = os.path.join(seq_dir, f"{name}.json")
        with open(seq_path, "w") as f:
            json.dump({"name": name, "ops": seq, "geometry": info}, f, indent=2)

        results.append({"name": name, **info})
        print(f"  OK {name}: vol={info['volume']:.1f}  faces={info['num_faces']}  "
              f"edges={info['num_edges']}  verts={info['num_vertices']}")

    print(f"\n  All {len(results)} parts passed.")
    return results


if __name__ == "__main__":
    test_primitives_export_and_validity()

