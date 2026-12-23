"""
Benchmark exact reconstruction: draw each STEP file, rebuild it, compare.

Only the drawing is given to the solver. A part with no answer counts as an
IoU of 0, and so does one that runs out of time. If a drawing has several
answers, the first one is scored. If the CAD kernel can't compare an answer with
the original, its IoU is an estimate and it does not count as exact.
"""

import argparse
import json
import multiprocessing
import os
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))


EXACT = 0.9999  # IoU


def evaluate(path, send):
    from build123d import import_step

    from drawing2part.cad_kernel.metrics import compare, volumetric_iou
    from drawing2part.exact.drawing import draw
    from drawing2part.exact.reconstruct import reconstruct

    row = {}
    start = time.time()
    try:
        part = import_step(path)
        send.send({"faces": dict(Counter(f.geom_type.name for f in part.faces()))})
        drawing = draw(part)
        send.send({"drawn": round(time.time() - start, 2)})
        result = reconstruct(drawing)
        row["seconds"] = round(time.time() - start, 2)
        row["answers"] = len(result.answers)
        if result.answers:
            first = result.answers[0]
            row.update(verified=first.verified, steps=first.steps)
            iou, measured = compare(first.part, part)
            row.update(iou=round(iou, 6), measured=measured)
            fits = [a for a in result.answers if a.verified]
            row["only_answer"] = result.complete and len(fits) == 1
            if not row["only_answer"] and row["iou"] <= EXACT:
                row["among_answers"] = any(
                    volumetric_iou(a.part, part) > EXACT for a in fits[1:]
                )
    except Exception as error:
        row["error"] = f"{type(error).__name__}: {error}"[:200]
    send.send(row)


def run(path, limit):
    """Evaluate one part in its own process, so a part that hangs can be stopped."""
    row = {"part": os.path.basename(path), "iou": 0.0, "verified": False, "answers": 0}
    receive, send = multiprocessing.Pipe(duplex=False)
    process = multiprocessing.Process(target=evaluate, args=(path, send), daemon=True)
    process.start()
    send.close()
    deadline = time.time() + limit
    try:
        while receive.poll(max(0, deadline - time.time())):
            row.update(receive.recv())
        row["error"] = f"stopped after {limit} s"
    except EOFError:
        if "seconds" not in row and "error" not in row:
            row["error"] = "the process died"
    process.kill()
    process.join()
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", help="folder with STEP files")
    parser.add_argument("--output", help="write the results to this JSON file")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--limit", type=int, default=60, help="seconds per part")
    args = parser.parse_args()

    paths = [
        os.path.join(args.folder, f)
        for f in sorted(os.listdir(args.folder))
        if f.lower().endswith((".step", ".stp"))
    ]
    # Load the libraries once; every part then starts from a copy of this process.
    multiprocessing.set_start_method("fork")
    import drawing2part.exact.reconstruct  # noqa: F401

    with ThreadPoolExecutor(args.workers) as pool:
        rows = list(pool.map(lambda path: run(path, args.limit), paths))
    n = len(rows)
    times = sorted(r.get("seconds", 0) for r in rows)
    summary = {
        "parts": n,
        "exact": sum(r["iou"] > EXACT for r in rows),
        "verified": sum(r["verified"] for r in rows),
        "verified_as_only_answer": sum(r["verified"] and r["only_answer"] for r in rows),
        "only_answer_but_wrong": sum(
            r["verified"] and r["only_answer"] and r["measured"] and r["iou"] <= EXACT
            for r in rows
        ),
        "not_comparable": sum(not r.get("measured", True) for r in rows),
        "several_answers": sum(r["verified"] and not r["only_answer"] for r in rows),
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
