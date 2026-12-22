"""
Benchmark exact reconstruction: draw each STEP file, rebuild it, compare.

Only the drawing is given to the solver. A part with no answer counts as an
IoU of 0. If a drawing has several answers, the first one is scored.
"""

import argparse
import json
import os
import sys
import time
from multiprocessing import Pool

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))


def evaluate(path):
    from build123d import import_step

    from drawing2part.cad_kernel.metrics import volumetric_iou
    from drawing2part.exact.drawing import draw
    from drawing2part.exact.reconstruct import reconstruct

    row = {"part": os.path.basename(path), "iou": 0.0, "verified": False, "answers": 0}
    start = time.time()
    try:
        part = import_step(path)
        result = reconstruct(draw(part))
        row["seconds"] = round(time.time() - start, 2)
        row["answers"] = len(result.answers)
        if result.answers:
            first = result.answers[0]
            row.update(verified=first.verified, steps=first.steps)
            row["iou"] = round(volumetric_iou(first.part, part), 6)
    except Exception as error:
        row["error"] = f"{type(error).__name__}: {error}"[:200]
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", help="folder with STEP files")
    parser.add_argument("--output", help="write the results to this JSON file")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()

    paths = [
        os.path.join(args.folder, f)
        for f in sorted(os.listdir(args.folder))
        if f.lower().endswith((".step", ".stp"))
    ]
    with Pool(args.workers, maxtasksperchild=40) as pool:
        rows = list(pool.imap(evaluate, paths))
    n = len(rows)
    times = sorted(r.get("seconds", 0) for r in rows)
    summary = {
        "parts": n,
        "exact": sum(r["iou"] > 0.9999 for r in rows),
        "verified": sum(r["verified"] for r in rows),
        "verified_but_wrong": sum(r["verified"] and r["iou"] <= 0.9999 for r in rows),
        "ambiguous": sum(r["answers"] > 1 for r in rows),
        "errors": sum("error" in r for r in rows),
        "mean_iou": round(sum(r["iou"] for r in rows) / n, 4),
        "median_seconds": times[n // 2],
    }
    print(json.dumps(summary, indent=2))
    if args.output:
        with open(args.output, "w", encoding="utf-8", newline="\n") as f:
            json.dump({"summary": summary, "rows": rows}, f, indent=1)


if __name__ == "__main__":
    main()
