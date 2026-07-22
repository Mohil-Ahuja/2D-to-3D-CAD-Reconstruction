# PyTorch Dataset for Drawing2Part
#
# Loads the orthographic view images and tokenized op sequences.

import json
import os
from PIL import Image
import torch
from torch.utils.data import Dataset
import torchvision.transforms as transforms


def _get_split_parts(data_dir: str, split: str) -> list:
    """Get list of part IDs for a given split from saved split files."""
    split_dir = os.path.join(data_dir, "splits")
    split_file = os.path.join(split_dir, f"{split}.txt")
    
    if os.path.exists(split_file):
        with open(split_file, 'r') as f:
            parts = [line.strip() for line in f if line.strip()]
        return parts
    else:
        raise FileNotFoundError(f"Split file not found: {split_file}")


class Drawing2PartDataset(Dataset):
    def __init__(self, data_dir: str, split: str = "train", transform=None):
        """
        Args:
            data_dir: Path to the root data directory (contains 'sequences', 'views', etc.)
            split: 'train', 'val', or 'test'
            transform: Optional torchvision transforms for the view images
        """
        self.data_dir = data_dir
        self.seq_dir = os.path.join(data_dir, "sequences")
        self.views_dir = os.path.join(data_dir, "views")
        
        # Load parts for this split from saved split files
        split_parts = _get_split_parts(data_dir, split)
        
        # Build sample list from split parts
        self.samples = []
        for part_id in split_parts:
            filename = f"{part_id}.json"
            if os.path.exists(os.path.join(self.seq_dir, filename)):
                self.samples.append(filename)
            else:
                print(f"Warning: Split file contains part {part_id} which does not exist in {self.seq_dir}")
        
        # Default transforms if none provided (convert to tensor, normalize)
        if transform is None:
            self.transform = transforms.Compose([
                transforms.ToTensor(),
                # Normalize grayscale images to [-1, 1]
                transforms.Normalize((0.5,), (0.5,))
            ])
        else:
            self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        filename = self.samples[idx]
        seq_path = os.path.join(self.seq_dir, filename)
        
        with open(seq_path, "r") as f:
            data = json.load(f)
            
        # Extract token sequence
        tokens = data["tokens"]
        
        # Load the 3 views
        views = {}
        for view_name in ["front", "top", "right"]:
            # Default to expected name if not in json
            img_name = data.get("views", {}).get(view_name, f"{data['part_id']}_{view_name}.png")
            img_path = os.path.join(self.views_dir, img_name)
            
            # Load as grayscale (1 channel)
            img = Image.open(img_path).convert("L")
            if self.transform:
                img = self.transform(img)
            views[view_name] = img
            
        # Stack views to [3, 1, 256, 256] - keep as separate views with single channel
        # Using torch.cat like in run_inference.py for consistency
        stacked_views = torch.cat([views["front"], views["top"], views["right"]], dim=0)

        # tokens to tensor
        tokens_tensor = torch.tensor(tokens, dtype=torch.long)
        
        return {
            "part_id": data["part_id"],
            "views": stacked_views,      # Shape [3, H, W]
            "tokens": tokens_tensor      # Shape [seq_len]
        }


def collate_fn(batch):
    """
    Custom collate to handle variable length token sequences.
    Pads sequences to max length in batch.
    """
    from drawing2part.data_gen.op_vocabulary import SPECIAL_TOKENS
    
    part_ids = [item["part_id"] for item in batch]
    views = torch.stack([item["views"] for item in batch])  # Shape: [batch, 3, 1, 256, 256]
    
    tokens = [item["tokens"] for item in batch]
    # pad_sequence requires a list of tensors
    padded_tokens = torch.nn.utils.rnn.pad_sequence(
        tokens, 
        batch_first=True, 
        padding_value=SPECIAL_TOKENS["PAD"]
    )
    
    return {
        "part_id": part_ids,
        "views": views,
        "tokens": padded_tokens
    }
