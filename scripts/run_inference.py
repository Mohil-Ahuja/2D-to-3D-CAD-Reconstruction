import argparse
import os
import sys
import torch
import json
from PIL import Image
import torchvision.transforms as transforms

# Add the project root to the path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from drawing2part.model.drawing2part_model import Drawing2PartModel
from drawing2part.data_gen.op_vocabulary import decode_sequence
from drawing2part.executor.sequence_executor import execute_op_sequence
from drawing2part.cad_kernel.step_export import export_part

def main():
    parser = argparse.ArgumentParser(description="Run inference and STEP export for Drawing2Part.")
    parser.add_argument("--model", type=str, required=True, help="Path to best_model.pt")
    parser.add_argument("--views", type=str, nargs=3, required=True, help="Paths to front, top, right views")
    parser.add_argument("--output", type=str, default="output.step", help="Output STEP file path")
    parser.add_argument("--device", type=str, default="cpu", help="Device (cuda or cpu)")
    
    args = parser.parse_args()
    
    device = torch.device(args.device)
    
    # 1. Load model
    model = Drawing2PartModel(pretrained=False).to(device)
    try:
        model.load_state_dict(torch.load(args.model, map_location=device))
        print(f"Loaded model weights from {args.model}")
    except Exception as e:
        print(f"Failed to load model weights: {e}")
        return
        
    model.eval()
    
    # 2. Load and preprocess views
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])
    
    views_tensors = []
    for view_path in args.views:
        if not os.path.exists(view_path):
            print(f"View not found: {view_path}")
            return
        img = Image.open(view_path).convert("L")
        views_tensors.append(transform(img))
        
    # Stack to [1, 3, H, W]
    stacked_views = torch.cat(views_tensors, dim=0).unsqueeze(0).to(device)
    
    # 3. Generate tokens
    print("Generating CAD sequence autoregressively...")
    pred_tokens = model.generate(stacked_views)
    
    # 4. Decode to sequence of op dicts
    pred_ops = decode_sequence(pred_tokens)
    
    # Print predicted sequence
    print("\nPredicted Operations:")
    print(json.dumps(pred_ops, indent=2))
    
    # 5. Execute sequence to build part
    print("\nExecuting operations...")
    part, log = execute_op_sequence(pred_ops)
    
    for msg in log:
        print(f"  {msg}")
        
    if part is not None:
        # 6. Export STEP
        success = export_part(part, args.output)
        if success:
            print(f"\nSuccess! Exported STEP file to {args.output}")
        else:
            print("\nFailed to export STEP file.")
    else:
        print("\nFailed to construct valid part from sequence.")

if __name__ == "__main__":
    main()
