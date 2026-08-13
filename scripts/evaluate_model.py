"""
Evaluation Metrics for Drawing2Part

Provides volumetric IoU, Chamfer distance, and sequence exact-match accuracy
for 2D-to-3D CAD reconstruction evaluation.
"""

import sys
import numpy as np
import os
import json
import torch
from typing import List, Dict, Any

# Add the project root to the path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from drawing2part.cad_kernel.primitives import sample_point_cloud, compute_volumetric_iou, compute_chamfer_distance


def compute_sequence_exact_match(pred_tokens: List[int], target_tokens: List[int]) -> Dict[str, Any]:
    """Compute sequence exact-match accuracy between predicted and target token sequences.
    
    Args:
        pred_tokens: Predicted token sequence (including SOS/EOS)
        target_tokens: Ground truth token sequence (including SOS/EOS)
    
    Returns:
        Dict with exact_match (bool), pred_length, target_length
    """
    exact_match = pred_tokens == target_tokens
    return {
        "exact_match": exact_match,
        "pred_length": len(pred_tokens),
        "target_length": len(target_tokens)
    }


def compute_comprehensive_metrics(pred_part, target_part, pred_sequence, target_sequence):
    """Compute all available metrics for a single prediction.
    
    Args:
        pred_part: Reconstructed part from predicted sequence
        target_part: Ground truth part 
        pred_sequence: Predicted token sequence
        target_sequence: Ground truth token sequence
    
    Returns:
        Dict with all computed metrics (vol_iou, chamfer, sequence_exact_match)
    """
    metrics = {}
    
    # Sequence exact-match
    seq_metrics = compute_sequence_exact_match(pred_sequence, target_sequence)
    metrics.update(seq_metrics)
    
    # Volumetric IoU
    vol_iou = compute_volumetric_iou(pred_part, target_part)
    metrics["vol_iou"] = vol_iou
    
    # Chamfer distance
    chamfer_dist = compute_chamfer_distance(pred_part, target_part)
    metrics["chamfer_distance"] = chamfer_dist
    
    return metrics


def run_evaluation(data_dir: str, model_path: str, device: str = "cpu"):
    """Run comprehensive evaluation on validation dataset.
    
    Loads the trained model, runs inference on validation parts,
    and computes volumetric IoU, Chamfer distance, and sequence
    exact-match accuracy.
    
    Args:
        data_dir: Path to dataset directory
        model_path: Path to saved model weights
        device: Device for computation (cpu or cuda)
    
    Returns:
        Dict with evaluation results and summary statistics
    """
    print("Setting up evaluation...")
    
    # Import here to avoid issues with missing pythonocc-core on import
    from drawing2part.model.drawing2part_model import Drawing2PartModel
    from drawing2part.data_gen.dataset import Drawing2PartDataset
    from drawing2part.data_gen.op_vocabulary import decode_sequence
    from drawing2part.executor.sequence_executor import execute_op_sequence
    
    # Load validation dataset
    val_dataset = Drawing2PartDataset(data_dir, split="val")
    print(f"Validation samples: {len(val_dataset)}")
    
    if len(val_dataset) == 0:
        print("No validation samples found!")
        return {"status": "error", "message": "No validation samples"}
    
    # Load model
    model = Drawing2PartModel().to(device)
    try:
        model.load_state_dict(torch.load(model_path, map_location=device))
        model.eval()
        print(f"Loaded model weights from {model_path}")
    except Exception as e:
        print(f"Failed to load model weights: {e}")
        return {"status": "error", "message": f"Model load failed: {e}"}
    
    # Setup metrics containers
    all_metrics = []
    successful_predictions = 0
    
    print("Running evaluation...")
    for i in range(len(val_dataset)):
        try:
            sample = val_dataset[i]
            part_id = sample["part_id"]
            print(f"  [{i+1}/{len(val_dataset)}] Processing {part_id}")
            
            # Get ground truth sequence from file
            seq_path = os.path.join(data_dir, "sequences", f"{part_id}.json")
            with open(seq_path, 'r') as f:
                gt_data = json.load(f)
            
            gt_sequence = gt_data["tokens"]
            gt_ops = gt_data["ops"]
            
            # Decode to build123d part
            gt_part = _build_part_from_sequence(gt_ops)
            
            # Prepare views
            views = sample["views"].unsqueeze(0).to(device)  # Add batch dimension
            
            # Generate prediction
            with torch.no_grad():
                pred_tokens = model.generate(views, max_len=64)
            
            # Decode prediction
            pred_ops = decode_sequence(pred_tokens)
            pred_part = _build_part_from_sequence(pred_ops)
            
            if pred_part is None:
                print(f"    WARNING: Failed to build part for {part_id}")
                all_metrics.append({
                    "part_id": part_id,
                    "status": "error",
                    "reason": "Failed to build part from predicted sequence"
                })
                continue
            
            # Compute metrics
            metrics = compute_comprehensive_metrics(pred_part, gt_part, pred_tokens, gt_sequence)
            metrics["part_id"] = part_id
            metrics["status"] = "success"
            
            all_metrics.append(metrics)
            successful_predictions += 1
            
        except Exception as e:
            print(f"    ERROR processing {sample['part_id'] if 'part_id' in locals() else 'sample'}: {e}")
            all_metrics.append({
                "part_id": sample["part_id"] if "part_id" in locals() else f"sample_{i}",
                "status": "error",
                "reason": str(e)
            })
    
    # Compute summary statistics
    successful_metrics = [m for m in all_metrics if m["status"] == "success"]
    
    summary = {
        "total_samples": len(val_dataset),
        "successful_predictions": successful_predictions,
        "success_rate": successful_predictions / len(val_dataset) if len(val_dataset) > 0 else 0,
        "sequence_exact_match": {
            "total": len(successful_metrics),
            "matches": sum(1 for m in successful_metrics if m["exact_match"]),
            "accuracy": sum(1 for m in successful_metrics if m["exact_match"]) / len(successful_metrics) if successful_metrics else 0
        },
        "volumetric_iou": {
            "mean": np.mean([m["vol_iou"] for m in successful_metrics]) if successful_metrics else 0,
            "median": np.median([m["vol_iou"] for m in successful_metrics]) if successful_metrics else 0,
            "min": np.min([m["vol_iou"] for m in successful_metrics]) if successful_metrics else 0,
            "max": np.max([m["vol_iou"] for m in successful_metrics]) if successful_metrics else 0
        },
        "chamfer_distance": {
            "mean": np.mean([m["chamfer_distance"] for m in successful_metrics]) if successful_metrics else 0,
            "median": np.median([m["chamfer_distance"] for m in successful_metrics]) if successful_metrics else 0,
            "min": np.min([m["chamfer_distance"] for m in successful_metrics]) if successful_metrics else 0,
            "max": np.max([m["chamfer_distance"] for m in successful_metrics]) if successful_metrics else 0
        },
        "detailed_results": all_metrics
    }
    
    return summary


def _build_part_from_sequence(ops):
    """Helper function to build a build123d part from operation sequence."""
    from drawing2part.executor.sequence_executor import execute_op_sequence
    part, log = execute_op_sequence(ops)
    if len(log) == 0 or any("Error" in msg for msg in log):
        return None
    return part


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Run Drawing2Part model evaluation")
    parser.add_argument("--model", type=str, required=True, help="Path to model weights (.pt file)")
    parser.add_argument("--data-dir", type=str, default="data/", help="Dataset directory")
    parser.add_argument("--output", type=str, help="Output JSON file for evaluation results")
    parser.add_argument("--device", type=str, default="cpu", help="Device (cpu or cuda)")
    
    args = parser.parse_args()
    
    results = run_evaluation(args.data_dir, args.model, args.device)
    
    print("\n" + "="*60)
    print("EVALUATION RESULTS")
    print("="*60)
    print(f"Total samples: {results['total_samples']}")
    print(f"Successful predictions: {results['successful_predictions']}")
    print(f"Success rate: {results['success_rate']:.2%}")
    print()
    
    seq = results["sequence_exact_match"]
    print("Sequence Exact-Match Accuracy:")
    print(f"  Matches: {seq['matches']}/{seq['total']}")
    print(f"  Accuracy: {seq['accuracy']:.2%}")
    print()
    
    vol = results["volumetric_iou"]
    print("Volumetric IoU:")
    print(f"  Mean: {vol['mean']:.3f}")
    print(f"  Median: {vol['median']:.3f}")
    print(f"  Range: {vol['min']:.3f} - {vol['max']:.3f}")
    print()
    
    cham = results["chamfer_distance"]
    print("Chamfer Distance (mm):")
    print(f"  Mean: {cham['mean']:.2f}")
    print(f"  Median: {cham['median']:.2f}")
    print(f"  Range: {cham['min']:.2f} - {cham['max']:.2f}")
    print()
    
    if args.output:
        with open(args.output, 'w') as f:
            json.dump(results, f, indent=2, default=str)
        print(f"Detailed results saved to {args.output}")
