import torch
import torch.nn as nn
from drawing2part.model.encoder import MultiViewEncoder
from drawing2part.model.decoder import SequenceDecoder
from drawing2part.data_gen.op_vocabulary import SPECIAL_TOKENS, allowed_tokens

class Drawing2PartModel(nn.Module):
    """
    Full seq2seq model: ViewEncoder -> fused_emb -> TransformerDecoder -> ops
    """
    def __init__(self, d_model=512, nhead=8, num_layers=4, max_seq_len=256, pretrained=True):
        super().__init__()
        
        self.encoder = MultiViewEncoder(view_dim=512, fused_dim=d_model, pretrained=pretrained)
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
    def generate(self, views, max_len=250):
        """
        Greedy decoding for one set of views, restricted to valid sequences.
        Args:
            views: [1, 3, H, W]
        Returns:
            list of predicted tokens, starting with SOS
        """
        self.eval()
        pad, eos = SPECIAL_TOKENS["PAD"], SPECIAL_TOKENS["EOS"]
        memory = self.encoder(views).unsqueeze(1)
        tokens = [SPECIAL_TOKENS["SOS"]]

        while len(tokens) <= max_len and tokens[-1] != eos:
            allowed = allowed_tokens(tokens)
            if len(allowed) == 1:
                tokens.append(allowed[0])
                continue
            tgt = torch.tensor([tokens], dtype=torch.long, device=views.device)
            # PAD positions are masked here because they are masked in training.
            logits = self.decoder(tgt, memory, tgt_key_padding_mask=(tgt == pad))
            scores = logits[0, -1, allowed.start:allowed.stop]
            tokens.append(allowed.start + int(scores.argmax()))

        return tokens
