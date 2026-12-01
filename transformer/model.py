import torch.nn as nn

from .layers import Decoder, DecoderLayer, Embeddings, Encoder, EncoderLayer, PositionalEncoding
from .masks import make_pad_mask, make_subsequent_mask


class Transformer(nn.Module):
    """Defaults are the paper's base model: N=6, d_model=512, d_ff=2048, h=8, dropout=0.1."""

    def __init__(self, src_vocab, tgt_vocab, N=6, d_model=512, d_ff=2048, h=8,
                 dropout=0.1, pad_idx=0, share_embeddings=True, use_pre_norm=False):
        super().__init__()
        self.pad_idx = pad_idx
        self.encoder = Encoder(EncoderLayer(d_model, h, d_ff, dropout, use_pre_norm), N, d_model, use_pre_norm)
        self.decoder = Decoder(DecoderLayer(d_model, h, d_ff, dropout, use_pre_norm), N, d_model, use_pre_norm)
        self.src_embed = nn.Sequential(Embeddings(src_vocab, d_model), PositionalEncoding(d_model, dropout))
        self.tgt_embed = nn.Sequential(Embeddings(tgt_vocab, d_model), PositionalEncoding(d_model, dropout))
        self.generator = nn.Linear(d_model, tgt_vocab)  # pre-softmax linear layer

        # one weight matrix shared by both embedding layers and the
        # pre-softmax linear layer. Requires a shared src/tgt vocabulary (e.g. joint BPE).
        if share_embeddings:
            assert src_vocab == tgt_vocab, "weight sharing needs a shared vocabulary"
            self.tgt_embed[0].lut.weight = self.src_embed[0].lut.weight
            self.generator.weight = self.src_embed[0].lut.weight

        # Xavier init (common in reference implementations; the paper doesn't specify).
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def encode(self, src, src_mask):
        return self.encoder(self.src_embed(src), src_mask)

    def decode(self, memory, src_mask, tgt, tgt_mask):
        return self.decoder(self.tgt_embed(tgt), memory, src_mask, tgt_mask)

    def forward(self, src, tgt_in):
        """src: (B, Ls) source tokens
        tgt_in: (B, Lt) target shifted right (starts with BOS)
        returns logits: (B, Lt, tgt_vocab)"""
        src_mask = make_pad_mask(src, self.pad_idx)
        tgt_mask = make_pad_mask(tgt_in, self.pad_idx) & make_subsequent_mask(tgt_in.size(1), tgt_in.device)
        memory = self.encode(src, src_mask)
        return self.generator(self.decode(memory, src_mask, tgt_in, tgt_mask))
