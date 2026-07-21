import argparse
import os
import sys

# Add the project root to the path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from drawing2part.model.train import train

def main():
    parser = argparse.ArgumentParser(description="Train Drawing2Part model.")
    parser.add_argument("--data-dir", type=str, default="data/", help="Dataset directory")
    parser.add_argument("--epochs", type=int, default=100, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate")
    parser.add_argument("--device", type=str, default="cuda", help="Device (cuda or cpu)")
    
    args = parser.parse_args()
    
    data_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', args.data_dir))
    
    train(
        data_dir=data_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        device=args.device
    )

if __name__ == "__main__":
    main()
