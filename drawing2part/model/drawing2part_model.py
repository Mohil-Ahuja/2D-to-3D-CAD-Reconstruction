import torch
import torch.nn as nn
from drawing2part.model.encoder import MultiViewEncoder
from drawing2part.model.decoder import SequenceDecoder
from drawing2part.data_gen.op_vocabulary import SPECIAL_TOKENS

class Drawing2PartModel(nn.Module):
    """
    Full seq2seq model: ViewEncoder -> fused_emb -> TransformerDecoder -> ops
    """
    def __init__(self, d_model=512, nhead=8, num_layers=4, max_seq_len=256):
        super().__init__()
        
        self.encoder = MultiViewEncoder(view_dim=512, fused_dim=d_model)
        self.decoder = SequenceDecoder(
            d_model=d_model, 
            nhead=nhead, 
            num_layers=num_layers, 
            max_seq_len=max_seq_len
        )
        
    def forward(self, views, tgt):
        """
        Training forward pass using teacher forcing.
        Args:
            views: [B, 3, H, W]
            tgt: [B, L] - The target sequence including SOS token.
        Returns:
            logits: [B, L, vocab_size]
        """
        # [B, d_model]
        fused_emb = self.encoder(views)
        
        # Transformer memory needs to be [B, S, d_model] where S is memory sequence length.
        # Since we have a single fused embedding representing the views, S=1.
        memory = fused_emb.unsqueeze(1) # [B, 1, d_model]
        
        # Create padding mask for target
        tgt_key_padding_mask = (tgt == SPECIAL_TOKENS["PAD"])
        
        # Generate causal mask for target
        tgt_mask = self.decoder.generate_square_subsequent_mask(tgt.size(1), tgt.device)
        
        # Forward decoder
        logits = self.decoder(
            tgt=tgt, 
            memory=memory, 
            tgt_mask=tgt_mask, 
            tgt_key_padding_mask=tgt_key_padding_mask
        )
        
        return logits

    @torch.no_grad()
    def generate(self, views, max_len=64, temperature=1.0):
        """
        Autoregressive generation for inference.
        Args:
            views: [1, 3, H, W] (Batched size 1 for simplicity)
        Returns:
            list of predicted tokens
        """
        self.eval()
        device = views.device
        
        # Encode views
        fused_emb = self.encoder(views)
        memory = fused_emb.unsqueeze(1)
        
        # Start token
        tgt = torch.tensor([[SPECIAL_TOKENS["SOS"]]], dtype=torch.long, device=device)
        
        for _ in range(max_len):
            logits = self.decoder(tgt, memory)
            # Get logits for the last token
            next_token_logits = logits[0, -1, :] / temperature
            
            # Greedy decoding
            next_token = torch.argmax(next_token_logits, dim=-1).unsqueeze(0).unsqueeze(0)
            
            # Append next token
            tgt = torch.cat([tgt, next_token], dim=1)
            
            if next_token.item() == SPECIAL_TOKENS["EOS"]:
                break
                
        return tgt[0].tolist()
