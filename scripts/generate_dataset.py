import argparse
import os
import sys

# Add the project root to the path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from drawing2part.data_gen.generator import generate_dataset

def main():
    parser = argparse.ArgumentParser(description="Generate synthetic 2D-to-3D CAD dataset.")
    parser.add_argument("--num-parts", type=int, default=10, help="Number of parts to generate")
    parser.add_argument("--output-dir", type=str, default="data/", help="Output directory for dataset")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    
    args = parser.parse_args()
    
    out_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', args.output_dir))
    
    generate_dataset(
        output_dir=out_dir,
        num_parts=args.num_parts,
        seed=args.seed
    )

if __name__ == "__main__":
    main()
