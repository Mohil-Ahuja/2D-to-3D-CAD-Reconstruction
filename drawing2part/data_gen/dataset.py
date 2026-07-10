# PyTorch Dataset for Drawing2Part
#
# Loads the orthographic view images and tokenized op sequences.

import json
import os
from PIL import Image
import torch
from torch.utils.data import Dataset
import torchvision.transforms as transforms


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
        
        # In a real setup, you'd load a split file (e.g. data/splits/train.txt)
        # For this prototype, we'll just scan the sequences dir and hash the ID 
        # to deterministically assign to train/val/test (80/10/10)
        # Filter to only load actual generated part files (starting with 'part_')
        all_files = sorted([f for f in os.listdir(self.seq_dir) if f.endswith(".json") and f.startswith("part_")])
        
        self.samples = []
        for f in all_files:
            part_id = f.replace(".json", "")
            # Simple hash-based split
            h = hash(part_id) % 10
            
            if split == "train" and h < 8:
                self.samples.append(f)
            elif split == "val" and h == 8:
                self.samples.append(f)
            elif split == "test" and h == 9:
                self.samples.append(f)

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
            
        # Stack views into shape [3, 1, 256, 256] -> [3, 256, 256]
        # Actually, let's keep them separate or stack as channels [3, H, W]
        # Stacking as channels is common if using a single CNN, but if using 
        # separate encoders, keeping them as [3, 1, H, W] is better.
        # We will stack along the channel dimension for simplicity:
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
    views = torch.stack([item["views"] for item in batch])
    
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
