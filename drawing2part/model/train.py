import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from drawing2part.data_gen.dataset import Drawing2PartDataset, collate_fn
from drawing2part.model.drawing2part_model import Drawing2PartModel
from drawing2part.data_gen.op_vocabulary import VOCAB_SIZE, SPECIAL_TOKENS


def train(data_dir: str, epochs=100, batch_size=32, lr=1e-4, device="cuda"):
    """
    Train the Drawing2Part seq2seq model.
    """
    device = torch.device(device if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Dataset
    train_dataset = Drawing2PartDataset(data_dir, split="train")
    val_dataset = Drawing2PartDataset(data_dir, split="val")
    
    train_loader = DataLoader(
        train_dataset, 
        batch_size=batch_size, 
        shuffle=True, 
        collate_fn=collate_fn,
        num_workers=0  # For Windows, 0 is safer
    )
    
    val_loader = DataLoader(
        val_dataset, 
        batch_size=batch_size, 
        shuffle=False, 
        collate_fn=collate_fn,
        num_workers=0
    )
    
    # Model
    model = Drawing2PartModel().to(device)
    
    # Loss & Optimizer
    # We ignore the PAD token in the loss calculation
    criterion = nn.CrossEntropyLoss(ignore_index=SPECIAL_TOKENS["PAD"])
    optimizer = optim.AdamW(model.parameters(), lr=lr)
    
    # Learning rate scheduler (cosine annealing)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    
    # TensorBoard
    log_dir = os.path.join(data_dir, "..", "logs")
    os.makedirs(log_dir, exist_ok=True)
    writer = SummaryWriter(log_dir=log_dir)
    
    best_val_loss = float('inf')
    model_dir = os.path.join(data_dir, "..", "models")
    os.makedirs(model_dir, exist_ok=True)
    
    for epoch in range(1, epochs + 1):
        # Training Phase
        model.train()
        train_loss = 0.0
        
        for batch_idx, batch in enumerate(train_loader):
            views = batch["views"].to(device)
            tokens = batch["tokens"].to(device)
            
            # The decoder input is the sequence except the last token
            # The target is the sequence except the first token (SOS)
            tgt_input = tokens[:, :-1]
            tgt_expected = tokens[:, 1:]
            
            optimizer.zero_grad()
            
            # Forward pass
            logits = model(views, tgt_input)
            
            # Compute loss
            # logits: [B, L, V] -> [B*L, V]
            # tgt_expected: [B, L] -> [B*L]
            loss = criterion(logits.reshape(-1, VOCAB_SIZE), tgt_expected.reshape(-1))
            
            # Backward pass
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            
        avg_train_loss = train_loss / len(train_loader)
        
        # Validation Phase
        model.eval()
        val_loss = 0.0
        
        with torch.no_grad():
            for batch in val_loader:
                views = batch["views"].to(device)
                tokens = batch["tokens"].to(device)
                
                tgt_input = tokens[:, :-1]
                tgt_expected = tokens[:, 1:]
                
                logits = model(views, tgt_input)
                loss = criterion(logits.reshape(-1, VOCAB_SIZE), tgt_expected.reshape(-1))
                
                val_loss += loss.item()
                
        avg_val_loss = val_loss / len(val_loader)
        
        # Logging
        print(f"Epoch {epoch:03d}/{epochs:03d} | Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f} | LR: {scheduler.get_last_lr()[0]:.6f}")
        writer.add_scalar("Loss/Train", avg_train_loss, epoch)
        writer.add_scalar("Loss/Validation", avg_val_loss, epoch)
        
        scheduler.step()
        
        # Save best model
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            save_path = os.path.join(model_dir, "best_model.pt")
            torch.save(model.state_dict(), save_path)
            print(f"  --> Saved new best model to {save_path}")
            
    writer.close()
    print("Training complete.")
