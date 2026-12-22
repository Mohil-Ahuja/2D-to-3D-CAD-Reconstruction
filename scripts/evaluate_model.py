"""Evaluate a trained model on a held-out split.

A part that cannot be built counts as an IoU of 0, so failures lower the mean.
The numbers in the README come from this script; see results/.
"""

import argparse
import json
import os
import statistics
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import torch

from drawing2part.cad_kernel.metrics import scale_free_iou, volumetric_iou
from drawing2part.data_gen.dataset import Drawing2PartDataset
from drawing2part.data_gen.op_vocabulary import decode_sequence
from drawing2part.executor.sequence_executor import execute_op_sequence
from drawing2part.model.drawing2part_model import Drawing2PartModel

MAX_NEW_TOKENS = 250  # the longest reference sequence in the dataset is 182 tokens


def build(ops):
    """Build a part, or return None if any operation failed."""
    part, log = execute_op_sequence(ops)
    if part is None or any(line.startswith("Error") for line in log):
        return None
    return part if part.volume > 1e-6 else None


def evaluate_sample(model, sample, data_dir, device):
    part_id = sample["part_id"]
    with open(os.path.join(data_dir, "sequences", f"{part_id}.json")) as f:
        truth = json.load(f)
    tokens = model.generate(sample["views"][None].to(device), max_len=MAX_NEW_TOKENS)
    ops = decode_sequence(tokens)
    row = {
        "part_id": part_id,
        "template": truth["template"],
        "exact_match": tokens == truth["tokens"],
        "op_types_match": [o["type"] for o in ops] == [o["type"] for o in truth["ops"]],
        "built": False,
        "iou": 0.0,
        "scale_free_iou": 0.0,
    }
    target = build(truth["ops"])
    if target is None:
        raise RuntimeError(f"{part_id}: the reference part does not build")
    try:
        pred = build(ops)
        if pred is not None:
            row["built"] = True
            row["iou"] = round(volumetric_iou(pred, target), 4)
            row["scale_free_iou"] = round(scale_free_iou(pred, target), 4)
    except Exception as exc:  # a predicted solid can break the CAD kernel
        row["error"] = str(exc)[:200]
    return row


def summarise(rows):
    def mean(key):
        return round(statistics.mean(float(r[key]) for r in rows), 4)

    templates = sorted({r["template"] for r in rows})
    return {
        "samples": len(rows),
        "exact_match": mean("exact_match"),
        "op_types_match": mean("op_types_match"),
        "built": mean("built"),
        "mean_iou": mean("iou"),
        "median_iou": round(statistics.median(r["iou"] for r in rows), 4),
        "mean_scale_free_iou": mean("scale_free_iou"),
        "mean_iou_by_template": {
            t: round(statistics.mean(r["iou"] for r in rows if r["template"] == t), 4)
            for t in templates
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="models/best_model.pt")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--limit", type=int, help="only evaluate the first N parts")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", help="write the summary and every row as JSON")
    args = parser.parse_args()

    model = Drawing2PartModel(pretrained=False).to(args.device)
    model.load_state_dict(torch.load(args.model, map_location=args.device, weights_only=True))
    model.eval()

    dataset = Drawing2PartDataset(args.data_dir, split=args.split)
    count = min(len(dataset), args.limit or len(dataset))
    rows, start = [], time.time()
    for i in range(count):
        rows.append(evaluate_sample(model, dataset[i], args.data_dir, args.device))
        if (i + 1) % 10 == 0:
            print(f"{i + 1}/{count} after {time.time() - start:.0f}s", flush=True)

    summary = {"split": args.split, **summarise(rows)}
    print(json.dumps(summary, indent=2))
    if args.output:
        os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
        with open(args.output, "w") as f:
            json.dump({"summary": summary, "rows": rows}, f, indent=1)


if __name__ == "__main__":
    main()
