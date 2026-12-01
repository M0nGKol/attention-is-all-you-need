import copy
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from .attention import MultiHeadAttention


class PositionwiseFeedForward(nn.Module):
    def __init__(self, d_model=512, d_ff=2048, dropout=0.1):
        super().__init__()
        self.w1 = nn.Linear(d_model, d_ff)
        self.w2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.w2(self.dropout(F.relu(self.w1(x))))


class Embeddings(nn.Module):

    def __init__(self, vocab_size, d_model):
        super().__init__()
        self.lut = nn.Embedding(vocab_size, d_model)
        self.d_model = d_model

    def forward(self, x):
        return self.lut(x) * math.sqrt(self.d_model)


class PositionalEncoding(nn.Module):

    def __init__(self, d_model, dropout=0.1, max_len=5000):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))  # (1, max_len, d_model), not trained

    def forward(self, x):
        return self.dropout(x + self.pe[:, : x.size(1)])


class SublayerConnection(nn.Module):

    def __init__(self, d_model, dropout, pre_norm=False):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.pre_norm = pre_norm

    def forward(self, x, sublayer):
        if self.pre_norm:
            return x + self.dropout(sublayer(self.norm(x)))
        return self.norm(x + self.dropout(sublayer(x)))


class EncoderLayer(nn.Module):

    def __init__(self, d_model, h, d_ff, dropout, pre_norm=False):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, h, dropout)
        self.ffn = PositionwiseFeedForward(d_model, d_ff, dropout)
        self.sub = nn.ModuleList([SublayerConnection(d_model, dropout, pre_norm) for _ in range(2)])

    def forward(self, x, src_mask):
        x = self.sub[0](x, lambda x: self.self_attn(x, x, x, src_mask))
        return self.sub[1](x, self.ffn)


class DecoderLayer(nn.Module):

    def __init__(self, d_model, h, d_ff, dropout, pre_norm=False):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, h, dropout)
        self.cross_attn = MultiHeadAttention(d_model, h, dropout)
        self.ffn = PositionwiseFeedForward(d_model, d_ff, dropout)
        self.sub = nn.ModuleList([SublayerConnection(d_model, dropout, pre_norm) for _ in range(3)])

    def forward(self, x, memory, src_mask, tgt_mask):
        x = self.sub[0](x, lambda x: self.self_attn(x, x, x, tgt_mask))
        x = self.sub[1](x, lambda x: self.cross_attn(x, memory, memory, src_mask))
        return self.sub[2](x, self.ffn)


class Encoder(nn.Module):

    def __init__(self, layer, N, d_model, pre_norm=False):
        super().__init__()
        self.layers = nn.ModuleList([copy.deepcopy(layer) for _ in range(N)])
        # Pre-norm stacks need one final LayerNorm; post-norm output is already normalised.
        self.norm = nn.LayerNorm(d_model) if pre_norm else nn.Identity()

    def forward(self, x, mask):
        for layer in self.layers:
            x = layer(x, mask)
        return self.norm(x)


class Decoder(nn.Module):

    def __init__(self, layer, N, d_model, pre_norm=False):
        super().__init__()
        self.layers = nn.ModuleList([copy.deepcopy(layer) for _ in range(N)])
        self.norm = nn.LayerNorm(d_model) if pre_norm else nn.Identity()

    def forward(self, x, memory, src_mask, tgt_mask):
        for layer in self.layers:
            x = layer(x, memory, src_mask, tgt_mask)
        return self.norm(x)
