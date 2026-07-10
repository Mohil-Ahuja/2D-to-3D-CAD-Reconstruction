import math
import torch
import torch.nn as nn
from drawing2part.data_gen.op_vocabulary import VOCAB_SIZE, SPECIAL_TOKENS

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=512):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        # [1, max_len, d_model]
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x):
        """x: [B, L, d_model]"""
        return x + self.pe[:, :x.size(1), :]


class SequenceDecoder(nn.Module):
    """
    Transformer Decoder predicting CAD op sequence autoregressively.
    """
    def __init__(self, vocab_size=VOCAB_SIZE, d_model=512, nhead=8, num_layers=4, max_seq_len=256):
        super().__init__()
        
        self.d_model = d_model
        
        # Token embedding
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=SPECIAL_TOKENS["PAD"])
        self.pos_encoder = PositionalEncoding(d_model, max_len=max_seq_len)
        
        # Transformer Decoder
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=d_model, 
            nhead=nhead, 
            dim_feedforward=d_model * 4,
            dropout=0.1,
            batch_first=True
        )
        self.transformer_decoder = nn.TransformerDecoder(decoder_layer, num_layers=num_layers)
        
        # Output head
        self.fc_out = nn.Linear(d_model, vocab_size)
        
    def generate_square_subsequent_mask(self, sz, device):
        """Generate a causal mask to prevent attending to future tokens."""
        mask = (torch.triu(torch.ones(sz, sz, device=device)) == 1).transpose(0, 1)
        mask = mask.float().masked_fill(mask == 0, float('-inf')).masked_fill(mask == 1, float(0.0))
        return mask

    def forward(self, tgt, memory, tgt_mask=None, tgt_key_padding_mask=None):
        """
        Args:
            tgt: [B, L] - Target sequence tokens
            memory: [B, 1, d_model] - Fused view embedding
            tgt_mask: [L, L] - Causal mask
            tgt_key_padding_mask: [B, L] - Padding mask
        Returns:
            logits: [B, L, vocab_size]
        """
        # Embed and add positional encoding
        # [B, L, d_model]
        tgt_emb = self.embedding(tgt) * math.sqrt(self.d_model)
        tgt_emb = self.pos_encoder(tgt_emb)
        
        if tgt_mask is None:
            tgt_mask = self.generate_square_subsequent_mask(tgt.size(1), tgt.device)
            
        # Transform
        # Output shape: [B, L, d_model]
        output = self.transformer_decoder(
            tgt=tgt_emb, 
            memory=memory,
            tgt_mask=tgt_mask,
            tgt_key_padding_mask=tgt_key_padding_mask
        )
        
        # Logits over vocab
        logits = self.fc_out(output)
        return logits
