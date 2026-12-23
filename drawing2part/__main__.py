"""Command line: python -m drawing2part drawing.dxf"""

import argparse
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(
        prog="python -m drawing2part",
        description="Turn a three-view DXF drawing into a STEP model that is checked against it.",
    )
    parser.add_argument("drawing", type=Path, help="DXF file, or a STEP file to draw with --draw")
    parser.add_argument("-o", "--output", type=Path, help="where to save the result")
    parser.add_argument("--draw", action="store_true", help="make a DXF drawing from a STEP file")
    args = parser.parse_args()

    from build123d import export_step, import_step

    from drawing2part.exact.drawing import draw
    from drawing2part.exact.dxf import read_dxf, write_dxf
    from drawing2part.exact.reconstruct import reconstruct

    if args.draw:
        output = args.output or args.drawing.with_suffix(".dxf")
        try:
            write_dxf(draw(import_step(args.drawing)), output)
        except ValueError as error:
            print(f"Could not draw the part: {error}")
            return 2
        print(f"Saved the drawing to {output}")
        return 0

    try:
        result = reconstruct(read_dxf(args.drawing))
    except ValueError as error:
        print(f"Could not read the drawing: {error}")
        return 2
    good = [a for a in result.answers if a.verified]
    if not result.answers:
        print("No part fits this drawing.")
        return 1
    output = args.output or args.drawing.with_suffix(".step")
    for n, answer in enumerate(good or result.answers[:1]):
        path = output if n == 0 else output.with_stem(f"{output.stem}-{n + 1}")
        export_step(answer.part, path)
        path.with_suffix(".py").write_text(answer.script, encoding="utf-8")
        print(f"Saved {path} and {path.with_suffix('.py').name} ({answer.steps} steps)")
    if not good:
        first = result.answers[0]
        print(f"Not verified: {len(first.differences)} lines differ when the part is drawn again.")
        for view, label, curve in first.differences[:10]:
            print(f"  {view} view, {label}: {curve}")
        return 1
    print("Verified: drawing the part again gives the same lines.")
    if len(good) > 1:
        more = "" if result.complete else " or more"
        print(f"The drawing is ambiguous: {len(good)}{more} different parts fit it.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
